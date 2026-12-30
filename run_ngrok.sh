#!/usr/bin/env bash
# Linux/macOS: GUI on this machine + public ngrok link.   bash run_ngrok.sh   (Ctrl+C stops both)
# One-time setup: install ngrok (https://ngrok.com/download), then: ngrok config add-authtoken YOUR_TOKEN
# Optional fixed link:  NGROK_DOMAIN=your-name.ngrok-free.dev bash run_ngrok.sh
cd "$(dirname "$0")" || exit 1
command -v ngrok >/dev/null || { echo "ngrok is not installed: see https://ngrok.com/download, then run: ngrok config add-authtoken YOUR_TOKEN"; exit 1; }
if curl -s -o /dev/null http://localhost:8501; then
  echo "Port 8501 is already in use: close the GUI that is running first (it is not in public mode)."; exit 1
fi
export WLD_PUBLIC=1   # public link: separate demo database, no real SMS (see wld/sms.py)
bash run_gui.sh &     # activates the conda environment and starts the GUI
GUI=$!
trap 'kill $GUI 2>/dev/null' EXIT
for _ in $(seq 60); do curl -s -o /dev/null http://localhost:8501/_stcore/health && break; kill -0 $GUI 2>/dev/null || exit 1; sleep 1; done
if [ -n "$NGROK_DOMAIN" ]; then ngrok http --url="https://$NGROK_DOMAIN" 8501; else ngrok http 8501; fi
