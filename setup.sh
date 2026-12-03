#!/usr/bin/env bash
# Installation för röstassistenten på Ventuno Q (Ubuntu). Kräver internet vid installationen.
set -e

# 1. Systempaket (ljud, Bluetooth, byggverktyg)
sudo apt update
sudo apt install -y python3-venv python3-pip portaudio19-dev libsndfile1 \
    pipewire pipewire-pulse wireplumber bluez curl

# 2. Ollama + modeller
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:8b      # språkmodellen (prova större, t.ex. qwen3:14b, om det går att köra)
ollama pull bge-m3        # embeddings för långtidsminnet

# 3. Python-miljö
python3 -m venv ~/assistant-venv
source ~/assistant-venv/bin/activate
pip install --upgrade pip
pip install faster-whisper sounddevice soundfile numpy requests \
    webrtcvad-wheels piper-tts ddgs

# 4. Svensk Piper-röst
mkdir -p ~/piper-voices
python3 -m piper.download_voices --data-dir ~/piper-voices sv_SE-nst-medium \
  || echo "Hämta rösten manuellt (sv_SE-nst-medium .onnx + .onnx.json) från rhasspy/piper-voices på Hugging Face till ~/piper-voices"

echo
echo "Klart. Starta med:"
echo "  source ~/assistant-venv/bin/activate && python3 assistant.py"
echo
echo "Bluetooth-headset (gör en gång):"
echo "  bluetoothctl"
echo "    power on / scan on / pair <MAC> / trust <MAC> / connect <MAC>"
echo "  Välj sedan headsetets profil 'HFP' om du vill använda dess mikrofon (sämre ljud än A2DP)."
