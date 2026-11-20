#!/usr/bin/env bash
# Control the PiDog from the Mac: copy the code to the robot, install it, run it.
#
#   ./pidog.sh setup pi@192.168.1.50   first time: copy + install on the robot (remembers the address)
#   ./pidog.sh run [options]           copy the latest code and start gesture control
#   ./pidog.sh eval [options]          copy the latest code and run the accuracy evaluation
#   ./pidog.sh sync                    only copy the code
#   ./pidog.sh ssh                     open a terminal on the robot
#   ./pidog.sh host [user@address]     show / change the saved robot address
#   ./pidog.sh webcam [options]        test on this Mac with its webcam (robot not needed)
#
# Options after run / eval / webcam go straight to the Python program,
# e.g.  ./pidog.sh run --hflip --voice-pitch 1.5
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
HOST_FILE="$HERE/.pidog-host"
REMOTE_DIR="pidog-gesture"          # folder in the robot user's home
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/pidog-%C" -o ControlPersist=10m
          -o ConnectTimeout=8 -o ServerAliveInterval=5)

die() { echo "ERROR: $*" >&2; exit 1; }

load_host() {
  [ -s "$HOST_FILE" ] || die "No robot address saved yet. Run: ./pidog.sh setup <user>@<robot-ip>"
  HOST="$(tr -d '[:space:]' < "$HOST_FILE")"
}

save_host() {
  [[ "$1" == *@* ]] || die "Use the form <user>@<robot-ip>, e.g. pi@192.168.1.50 (or pi@pidog.local)"
  printf '%s\n' "$1" > "$HOST_FILE"
  HOST="$1"
  echo "Saved robot address: $HOST"
}

rssh() { mkdir -p "$HOME/.ssh"; ssh "${SSH_OPTS[@]}" "$@"; }

check_reachable() {
  echo "== Connecting to $HOST (type the robot's password if asked) ..."
  rssh "$HOST" true || die "Can't reach $HOST. Is the robot on, on the same WiFi, and is the address right?
       Change it with: ./pidog.sh host <user>@<robot-ip>"
}

sync_code() {
  echo "== Copying the code to $HOST:~/$REMOTE_DIR"
  rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
    --exclude .venv --exclude logs --exclude pidog_gesture/models --exclude __pycache__ \
    --exclude .DS_Store --exclude .pidog-host --exclude '*.part' \
    "$HERE/" "$HOST:$REMOTE_DIR/"
}

open_video_later() {
  local addr="${HOST#*@}"
  echo "== Video: http://$addr:8000 (opens in your browser in a few seconds)"
  ( sleep 10; open "http://$addr:8000" >/dev/null 2>&1 || true ) &
}

run_remote() {   # $1 = python module, rest = options
  local module="$1"; shift
  local args=""
  [ $# -gt 0 ] && args="$(printf ' %q' "$@")"
  check_reachable
  sync_code
  rssh "$HOST" "[ -x ~/$REMOTE_DIR/.venv/bin/python ]" ||
    die "Not installed on the robot yet. Run: ./pidog.sh setup"
  open_video_later
  echo "== Starting on the robot (Ctrl+C to stop; sudo may ask for the password)"
  rssh -t "$HOST" "cd ~/$REMOTE_DIR && sudo .venv/bin/python -m $module$args"
}

cmd="${1:-help}"
[ $# -gt 0 ] && shift

case "$cmd" in
  setup)
    if [ $# -gt 0 ]; then save_host "$1"; shift; else load_host; fi
    check_reachable
    sync_code
    echo "== Installing on the robot (takes a few minutes the first time)"
    rssh -t "$HOST" "bash ~/$REMOTE_DIR/scripts/pi_install.sh"
    ;;
  run)    load_host; run_remote pidog_gesture "$@" ;;
  eval)   load_host; run_remote pidog_gesture.evaluate "$@" ;;
  sync)   load_host; check_reachable; sync_code; echo "== Done" ;;
  ssh)    load_host; rssh -t "$HOST" "cd ~/$REMOTE_DIR 2>/dev/null; exec \$SHELL -l" ;;
  host)
    if [ $# -gt 0 ]; then save_host "$1"; else load_host; echo "$HOST"; fi
    ;;
  webcam)
    [ -x "$HERE/.venv/bin/python" ] || {
      echo "== Creating the Mac venv (first time only)"
      python3 -m venv "$HERE/.venv"
      "$HERE/.venv/bin/pip" install -q --upgrade pip
      "$HERE/.venv/bin/pip" install -r "$HERE/requirements.txt"
    }
    cd "$HERE" && exec .venv/bin/python -m pidog_gesture --camera webcam --no-robot --show "$@"
    ;;
  help|-h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "Unknown command '$cmd'. Run ./pidog.sh help" ;;
esac
