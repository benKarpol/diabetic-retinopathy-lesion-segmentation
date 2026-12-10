#!/bin/bash
# UI screenshots with the app's DEFAULT configuration (checkpoints/standard + services/inference_service/thresholds_direct.json = the clean models); run when the machine is idle.
cd "$(dirname "$0")/../.."
P=$PWD/reproduction/clean_protocol
nohup .venv/bin/python services/frontend_service/frontend_app/app.py > $P/logs/stdout_app.txt 2>&1 &
APP=$!
until curl -s -o /dev/null http://127.0.0.1:5050/; do sleep 3; done
.venv/bin/python $P/ui_screenshots_clean.py > $P/logs/stdout_ui.txt 2>&1
kill $APP
