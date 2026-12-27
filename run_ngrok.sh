#!/usr/bin/env bash
# Linux/macOS: GUI on this machine + public ngrok link. Needs: ngrok installed and `ngrok config add-authtoken ...` done.
cd "$(dirname "$0")"
python -m streamlit run lane_gui.py &
sleep 10
if [ -n "$NGROK_DOMAIN" ]; then ngrok http --url="https://$NGROK_DOMAIN" 8501; else ngrok http 8501; fi
