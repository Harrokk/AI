#!/usr/bin/env python3
"""
Lokal röstassistent för Arduino Ventuno Q (Ubuntu).

Kedja:  mikrofon -> VAD -> faster-whisper -> Ollama (LLM + verktyg) -> Piper -> hörlurar

Minne:
  * Korttid:  samtalshistoriken (de senaste turerna) hålls i RAM.
  * Långtid:  SQLite-fil med (a) fakta som assistenten sparar via verktyget
              `remember` (hämtas med embeddings) och (b) en löpande
              sammanfattning av tidigare samtal.

Ljudenheter: strömmen öppnas på nytt för varje replik och PortAudio
initieras om, så ett USB- eller Bluetooth-headset som kopplas in
under körning används automatiskt (följer systemets standardenhet).
"""
import collections
import json
import os
import queue
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from datetime import datetime

import numpy as np
import requests
import sounddevice as sd
import soundfile as sf
import webrtcvad
from faster_whisper import WhisperModel

# ----------------------------- Inställningar -----------------------------
OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")          # byt mot större för mer intelligens
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")         # flerspråkig, funkar bra på svenska
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")      # small / medium / large-v3
LANG = os.getenv("LANG_CODE", "sv")
PIPER_VOICE = os.getenv("PIPER_VOICE", os.path.expanduser("~/piper-voices/sv_SE-nst-medium.onnx"))
DB_PATH = os.getenv("MEMORY_DB", os.path.expanduser("~/assistant_memory.db"))
WAKE_WORD = os.getenv("WAKE_WORD", "").lower()           # t.ex. "hej dator"; tomt = alltid lyssnande
MAX_TURNS_IN_RAM = 8                                      # därefter sammanfattas äldre tur
SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME = SAMPLE_RATE * FRAME_MS // 1000
SILENCE_FRAMES = 30                                       # ~0,9 s tystnad avslutar en replik
MAX_FRAMES = 1000                                         # max ~30 s per replik

# ------------------------------ Ljud in/ut -------------------------------
def refresh_audio_devices():
    """Läs om ljudenheter så nyinkopplade headset hittas."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


def record_utterance():
    """Blockerar tills en hel replik fångats. Returnerar float32-array (16 kHz mono)."""
    refresh_audio_devices()
    vad = webrtcvad.Vad(2)
    ring = collections.deque(maxlen=10)
    frames, started, silence = [], False, 0
    with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=FRAME) as stream:
        while True:
            data, _ = stream.read(FRAME)
            data = bytes(data)
            speech = vad.is_speech(data, SAMPLE_RATE)
            if not started:
                ring.append((data, speech))
                if sum(1 for _, s in ring if s) >= 7:
                    started = True
                    frames = [d for d, _ in ring]
            else:
                frames.append(data)
                silence = 0 if speech else silence + 1
                if silence > SILENCE_FRAMES or len(frames) > MAX_FRAMES:
                    break
    pcm = np.frombuffer(b"".join(frames), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


class Speaker:
    """Pipers TTS i bakgrundstråd så vi kan börja tala medan LLM:n fortfarande skriver."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, text):
        text = re.sub(r"[*#_`~>|]", "", text)
        text = re.sub(r"[\U0001F000-\U0001FFFF\u2600-\u27BF]", "", text).strip()
        if text:
            self.q.put(text)

    def wait(self):
        self.q.join()

    def _worker(self):
        while True:
            text = self.q.get()
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                    subprocess.run(
                        ["python3", "-m", "piper", "-m", PIPER_VOICE, "-f", f.name],
                        input=text.encode(), check=True, capture_output=True,
                    )
                    data, sr = sf.read(f.name, dtype="float32")
                    sd.play(data, sr)
                    sd.wait()
            except Exception as e:
                print(f"[TTS-fel] {e}")
            finally:
                self.q.task_done()


# -------------------------------- Minne ----------------------------------
def embed(text):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": text}, timeout=60)
    r.raise_for_status()
    v = np.array(r.json()["embeddings"][0], dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


class Memory:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, text TEXT, emb BLOB, ts REAL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT)")
        self.db.commit()

    def add_fact(self, text):
        e = embed(text)
        for _, blob in self.db.execute("SELECT text, emb FROM facts"):
            if float(np.dot(e, np.frombuffer(blob, dtype=np.float32))) > 0.92:
                return "Redan sparat."
        self.db.execute("INSERT INTO facts(text, emb, ts) VALUES (?,?,?)", (text, e.tobytes(), time.time()))
        self.db.commit()
        return "Sparat."

    def search(self, query, k=4, min_score=0.45):
        e = embed(query)
        scored = []
        for text, blob in self.db.execute("SELECT text, emb FROM facts"):
            s = float(np.dot(e, np.frombuffer(blob, dtype=np.float32)))
            if s >= min_score:
                scored.append((s, text))
        return [t for _, t in sorted(scored, reverse=True)[:k]]

    def get_summary(self):
        row = self.db.execute("SELECT value FROM kv WHERE key='summary'").fetchone()
        return row[0] if row else ""

    def set_summary(self, text):
        self.db.execute("INSERT OR REPLACE INTO kv(key, value) VALUES('summary', ?)", (text,))
        self.db.commit()


# ------------------------------- Verktyg ---------------------------------
def web_search(query):
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        results = DDGS().text(query, max_results=5)
        return "\n".join(f"- {r['title']}: {r['body']} ({r['href']})" for r in results) or "Inga träffar."
    except Exception as e:
        return f"Sökningen misslyckades: {e}"


TOOLS = [
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Sök på internet efter aktuell eller faktabaserad information.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "remember",
        "description": "Spara ett varaktigt faktum om användaren eller något användaren ber dig komma ihåg.",
        "parameters": {"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]}}},
]

# --------------------------------- LLM -----------------------------------
SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+|\n+")


def llm_chat(messages, on_sentence=None, use_tools=True):
    """Strömmar svaret från Ollama. Anropar on_sentence per färdig mening. Returnerar (text, tool_calls)."""
    payload = {
        "model": LLM_MODEL, "messages": messages, "stream": True, "think": False,
        "options": {"num_ctx": 8192},
    }
    if use_tools:
        payload["tools"] = TOOLS
    content, buf, tool_calls = "", "", []
    with requests.post(f"{OLLAMA}/api/chat", json=payload, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line).get("message", {})
            if msg.get("tool_calls"):
                tool_calls += msg["tool_calls"]
            piece = msg.get("content", "")
            if piece:
                content += piece
                buf += piece
                parts = SENTENCE_END.split(buf)
                for sentence in parts[:-1]:
                    if on_sentence:
                        on_sentence(sentence)
                buf = parts[-1]
    if buf.strip() and on_sentence:
        on_sentence(buf)
    return content, tool_calls


def build_system_prompt(memory, user_text):
    facts = memory.search(user_text)
    summary = memory.get_summary()
    p = (
        "Du är en hjälpsam röstassistent. Svara på svenska, kort och i talspråk. "
        "Använd inga listor, rubriker eller markdown, eftersom svaret läses upp högt. "
        "Använd web_search när du behöver aktuell eller osäker information. "
        "Använd remember när användaren berättar något varaktigt om sig själv eller ber dig komma ihåg något. "
        f"Dagens datum och tid: {datetime.now():%Y-%m-%d %H:%M}."
    )
    if summary:
        p += f"\n\nSammanfattning av tidigare samtal:\n{summary}"
    if facts:
        p += "\n\nRelevanta saker du har sparat:\n" + "\n".join(f"- {f}" for f in facts)
    return p


def run_tool(call, memory):
    fn = call["function"]
    name, args = fn["name"], fn.get("arguments", {})
    if isinstance(args, str):
        args = json.loads(args)
    print(f"[verktyg] {name} {args}")
    if name == "web_search":
        return name, web_search(args.get("query", ""))
    if name == "remember":
        return name, memory.add_fact(args.get("fact", ""))
    return name, "Okänt verktyg."


def summarize_old_turns(memory, old_messages):
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old_messages if m.get("content"))
    prompt = [
        {"role": "system", "content": "Uppdatera sammanfattningen av samtalet. Behåll viktiga fakta, beslut och användarens preferenser. Max 150 ord, på svenska."},
        {"role": "user", "content": f"Tidigare sammanfattning:\n{memory.get_summary() or '(ingen)'}\n\nNya meddelanden:\n{transcript}"},
    ]
    text, _ = llm_chat(prompt, use_tools=False)
    memory.set_summary(text.strip())


# ------------------------------- Huvudloop -------------------------------
def main():
    print("Laddar taligenkänning (första gången hämtas modellen)...")
    stt = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    memory = Memory(DB_PATH)
    speaker = Speaker()
    history = []
    print("Klar. Prata när du vill. Ctrl+C avslutar.")

    while True:
        try:
            audio = record_utterance()
            segments, _ = stt.transcribe(audio, language=LANG, beam_size=1)
            user_text = " ".join(s.text.strip() for s in segments).strip()
            if len(user_text) < 2:
                continue
            print(f"Du: {user_text}")
            if WAKE_WORD:
                if WAKE_WORD not in user_text.lower():
                    continue
                user_text = re.sub(re.escape(WAKE_WORD), "", user_text, flags=re.I).strip(" ,.!") or "Hej"

            history.append({"role": "user", "content": user_text})
            system = {"role": "system", "content": build_system_prompt(memory, user_text)}

            # Verktygsloop: modellen kan anropa verktyg flera gånger innan den svarar
            for _ in range(4):
                msgs = [system] + history
                text, calls = llm_chat(msgs, on_sentence=speaker.say)
                if calls:
                    history.append({"role": "assistant", "content": text, "tool_calls": calls})
                    for c in calls:
                        name, result = run_tool(c, memory)
                        history.append({"role": "tool", "tool_name": name, "content": result})
                    continue
                history.append({"role": "assistant", "content": text})
                break
            print(f"AI: {text}")
            speaker.wait()

            # Korttid -> sammanfattning när historiken blir för lång
            if len(history) > MAX_TURNS_IN_RAM * 2:
                cut = len(history) // 2
                old, history = history[:cut], history[cut:]
                while history and history[0]["role"] != "user":
                    old.append(history.pop(0))
                summarize_old_turns(memory, [m for m in old if m["role"] in ("user", "assistant")])

        except KeyboardInterrupt:
            print("\nHej då!")
            break
        except Exception as e:
            print(f"[fel] {e}")
            time.sleep(1)


if __name__ == "__main__":
    main()
