#!/usr/bin/env bash
# Runs ON THE ROBOT (Raspberry Pi). Started by ./pidog.sh setup from the laptop.
# Does steps 1, 2, 4 and 5 of the README install: system packages, venv, MediaPipe, check.
set -euo pipefail

cd "$(dirname "$0")/.."
echo "== PiDog install in $(pwd)"

codename=$( (. /etc/os-release && echo "${VERSION_CODENAME:-unknown}") 2>/dev/null || echo unknown)
numpy_major=$(python3 -c "import numpy; print(numpy.__version__.split('.')[0])" 2>/dev/null || echo "none")
echo "== OS: $codename | system numpy major: $numpy_major"

echo "== System packages (sudo may ask for the robot's password)"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-picamera2 libportaudio2

if [ ! -x .venv/bin/python ]; then
  echo "== Creating venv (with system site packages, for pidog + picamera2)"
  python3 -m venv --system-site-packages .venv
fi
.venv/bin/pip install -q --upgrade pip

if [ "$codename" = "bookworm" ] || [ "$numpy_major" = "1" ]; then
  echo "== Installing MediaPipe (bookworm / numpy 1.x constraints)"
  .venv/bin/pip install -r requirements.txt -c constraints-bookworm.txt
else
  echo "== Installing MediaPipe"
  .venv/bin/pip install -r requirements.txt
fi

echo "== Downloading the hand model"
.venv/bin/python -c "from pidog_gesture.hand_tracker import ensure_model; ensure_model()"

echo "== Checking the install"
ok=1
.venv/bin/python -c "import mediapipe, picamera2; print('mediapipe + picamera2 OK')" || ok=0
.venv/bin/python -c "import pidog; print('pidog OK')" || {
  ok=0
  echo "!! The 'pidog' library is missing. Install SunFounder's robot-hat, vilib and pidog first"
  echo "!! (official PiDog V2 guide), then run ./pidog.sh setup again."
}
.venv/bin/python -m unittest discover -s tests 2>&1 | tail -3

if [ "$ok" = 1 ]; then
  echo "== DONE. From the laptop: ./pidog.sh run"
else
  echo "== Install finished WITH PROBLEMS (see the !! lines above)"
  exit 1
fi
