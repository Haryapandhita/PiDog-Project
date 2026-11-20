# PiDog Gesture Control

Control a **SunFounder PiDog V2** (Raspberry Pi 5) with hand gestures through the robot's camera.
Hand detection uses MediaPipe Hand Landmarker, while **the gesture classifier, decision logic,
robot controller and personality are custom-built** (not SunFounder's bundled examples). The `pidog`
library is only used as the driver for the servos, sensors, lights and sound.

## Gestures

| Gesture | Command | Type | Dog sound | Example line |
|---|---|---|---|---|
| ✋ Open palm | Stand / stop | posture | pant | "Freeze! I'm a statue now." |
| ✊ Fist | Sit | posture | bark / pant | "Sit? Easy! Where's my treat?" |
| 👎 Thumb down | Lie down | posture | snoring | "Belly rubs are now open!" |
| ☝️ Point up | Walk forward | keeps moving | bark / woohoo | "Zoomies activated!" |
| 👇 Point down | Walk backward | keeps moving | confused | "Moonwalk mode, engaged!" |
| 👈 Point to image left | Turn left | keeps moving | bark | "Lefty loosey!" |
| 👉 Point to image right | Turn right | keeps moving | bark | "Righty tighty!" |
| 👍 Thumb up | Happy (tail wag) | trick | woohoo / bark | "Tail wag level: maximum!" |
| ✌️ Victory | Trick (stretch) | trick | howling | "Showtime, baby!" |
| 🤘 Rock sign (index + pinky up, middle + ring down) | Open / close the **trick menu** | menu | bark | "Ooh, the trick menu! Pick one!" |

"Left/right" are from the robot camera's point of view: the robot turns toward where you point.

### Trick menu: every action and sound from SunFounder's function demonstration

The trick menu holds all 27 items from SunFounder's `2_function_demonstration.py`, in the same order:

| # | Actions | # | Sounds |
|---|---|---|---|
| 1 | stand | 16 | angry |
| 2 | sit | 17 | confused_1 |
| 3 | lie | 18 | confused_2 |
| 4 | lie_with_hands_out | 19 | confused_3 |
| 5 | trot | 20 | growl_1 |
| 6 | forward | 21 | growl_2 |
| 7 | backward | 22 | howling |
| 8 | turn_left | 23 | pant |
| 9 | turn_right | 24 | single_bark_1 |
| 10 | doze_off | 25 | single_bark_2 |
| 11 | stretch | 26 | snoring |
| 12 | push_up | 27 | woohoo |
| 13 | shake_head | | |
| 14 | tilting_head | | |
| 15 | wag_tail | | |

How to use it:

1. Show the **rock sign 🤘** (index + pinky up, middle + ring folded; the thumb can be in or out, so 🤟
   works too). The dog barks, the light turns yellow and
   it says the current item, e.g. *"Trick menu! Point to pick, thumbs up to go! Stand?"*
2. **👉 Point right** = next item, **👈 point left** = previous item. The dog says each item's name
   (*"Push up?"*). Keep pointing to keep scrolling (one item every 1.5 s); the list wraps around.
3. **👍 Thumb up** = do it. Actions run with the same speeds as SunFounder's demo (fewer repeats);
   sounds simply play. The menu stays open so you can pick another one.
4. **Hold ✋ open palm** or the **rock sign 🤘** for about half a second to close the menu. It also closes by
   itself after 20 seconds without any gesture.

A fist does nothing inside the menu: your hand briefly makes a fist when you switch from pointing to
thumb up, and that used to close the menu by accident. For the same reason, closing needs a short hold,
and for 3 seconds after the menu closes every gesture is ignored (a gesture that was already showing must
be shown again), so leaving the menu never triggers a command by accident.

While the menu is open the normal gestures do nothing, so the dog won't walk off while you browse.
The video at `http://<robot-ip>:8000` shows the current item, e.g. `MENU 12/27: Push up`.
The menu remembers the last item, so reopening it starts where you left off.

**Keeps moving (one-shot mode, default):** show a movement gesture once, then you can lower your
hand. The robot keeps moving until you give another gesture: ✋ open palm to stop, or another
movement gesture to change direction. Safety nets: the robot stops by itself after 10 seconds
(`--move-timeout`) or when there is an obstacle ahead.
Prefer the old behavior (robot moves only while the gesture is held)? Use `--hold-to-move`.

**More features:**
- **Anti-flicker stabilizer**: a new gesture is accepted only when it appears in at least 4 of the last 6 frames.
- **Movement time limit**: in one-shot mode the robot stops by itself after 10 seconds of moving.
  In `--hold-to-move` mode it stops when the hand has been gone for more than 0.8 seconds.
- **Auto brake**: the ultrasonic sensor stops the robot when an obstacle is closer than 20 cm while walking
  forward. In one-shot mode the forward move is cancelled completely (the robot does not start walking
  again by itself once the obstacle is removed).
- **Head follows your hand**: while idle, the robot turns its head to follow your hand.
- **RGB light feedback**: light color and pattern change with each command and when a hand is visible.
- **Debug video in the browser**: `http://<robot-ip>:8000` shows the hand skeleton, gesture and FPS.
- **CSV logs + accuracy evaluation tool** for your report.
- **Personality**: for every command PiDog plays a real dog sound (bark, growl, howl, snore, ...) and then
  says a cheerful, funny line. Each command has several lines picked at random, never the same one twice
  in a row. Speech uses the offline TTS that ships with the pidog library (Piper / Pico2Wave / Espeak);
  no Ollama or internet needed, except Piper downloading its voice model once on first use.

## Code layout

```
pidog_gesture/
  __main__.py            main program (camera loop -> detection -> decision -> robot)
  gesture_classifier.py  gesture classification from 21 landmarks + stabilizer   (pure Python)
  commander.py           gesture -> command decision logic, timeouts, cooldowns, menu   (pure Python)
  menu.py                trick menu: the 27 demo actions and sounds   (pure Python)
  robot.py               PiDog execution on a worker thread + head tracking + auto brake
  voice.py               dog sounds + cheerful speech, dialogue lines per command
  hand_tracker.py        MediaPipe Hand Landmarker wrapper
  camera.py              Picamera2 (robot) or webcam (laptop)
  preview.py             overlay drawing + MJPEG video server
  evaluate.py            per-gesture accuracy tool + confusion matrix
  models/                hand_landmarker.task model (downloaded automatically if missing)
tests/test_logic.py      50 unit tests (no camera/robot needed)
```

Data flow:

```
Camera -> MediaPipe (21 hand points) -> classify() -> GestureStabilizer -> GestureCommander -> PidogRobot (worker thread) -> servos / lights
                                                                                                        \-> Voice (audio thread) -> dog sound, then speech
```

---

## Quick start from a Mac (one command)

`pidog.sh` does the whole install and run from the laptop over SSH: it copies the code to the robot,
runs the install steps below on it (`scripts/pi_install.sh`), and starts the program.
SunFounder's `robot-hat`, `vilib` and `pidog` must already be on the robot (see the note below).
The Mac and the robot must be on the same WiFi.

```bash
cd ~/Documents/GitHub/PiDog-Project/pidog-gesture
./pidog.sh setup <user>@<robot-ip>   # first time only; remembers the address
./pidog.sh run                       # gesture control; the video opens in the browser
```

| Command | What it does |
|---|---|
| `./pidog.sh setup [user@ip]` | copy + install on the robot (safe to run again) |
| `./pidog.sh run [options]` | copy the latest code and start gesture control with sudo |
| `./pidog.sh eval [options]` | copy the latest code and run the accuracy evaluation |
| `./pidog.sh sync` | only copy the code |
| `./pidog.sh ssh` | open a terminal on the robot |
| `./pidog.sh host [user@ip]` | show / change the saved robot address |
| `./pidog.sh webcam [options]` | test on the Mac's webcam without the robot |

Options after `run` / `eval` / `webcam` go to the program, e.g. `./pidog.sh run --hflip --voice-pitch 1.5`.
You type the robot's password at most once every 10 minutes. Ctrl+C stops the robot.

## Installing on the Raspberry Pi 5

> Use **64-bit Raspberry Pi OS**. SunFounder's libraries (`robot-hat` branch 2.5.x, `vilib`, `pidog`)
> must already be installed following the official PiDog V2 guide. If your robot has already run
> SunFounder's examples, this part is done.

### 1. Check the OS and numpy version

```bash
cat /etc/os-release | grep VERSION_CODENAME
python3 -c "import numpy; print(numpy.__version__)"
```

Write down the result. For `bookworm` or numpy 1.x use step 4a. For `trixie` or numpy 2.x use step 4b.

### 2. System packages

```bash
sudo apt update
sudo apt install -y python3-venv python3-picamera2 libportaudio2
```

`libportaudio2` is needed by one of MediaPipe's dependencies (`sounddevice`).

### 3. Copy the project to the robot

From the laptop (PowerShell), in the folder that contains this project:

```bash
scp -r pidog-gesture <user>@<robot-ip>:~/
```

Or use WinSCP / FileZilla if you prefer.

### 4. Virtual environment + MediaPipe

On the robot (over SSH):

```bash
cd ~/pidog-gesture
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
```

`--system-site-packages` matters: it lets the venv use the `pidog` and `picamera2` packages already
installed on the system.

**4a. Bookworm / numpy 1.x:**

```bash
pip install -r requirements.txt -c constraints-bookworm.txt
```

**4b. Trixie / numpy 2.x:**

```bash
pip install -r requirements.txt
```

### 5. Check the install

```bash
python -c "import mediapipe, pidog, picamera2; print('all OK')"
python -m unittest discover -s tests
```

---

## Running

PiDog's dog sound effects **need sudo**, so run the program with the venv's Python under sudo:

```bash
cd ~/pidog-gesture
sudo .venv/bin/python -m pidog_gesture
```

(Without sudo it still works, but you only get the speech, not the dog sounds. A warning is printed once.)

Open `http://<robot-ip>:8000` in a laptop/phone browser to see the video and detection results.
Press `Ctrl+C` to quit; the robot releases its servos safely.

Common options:

| Option | What it does |
|---|---|
| `--no-robot` | test detection only, the robot does not move |
| `--hflip` / `--vflip` | flip the image if the camera is upside down / mirrored |
| `--no-head-track` | disable head following the hand |
| `--obstacle-cm 30` | change the auto-brake distance (0 = off) |
| `--window 8 --min-count 6` | stricter stabilizer (slower but more certain) |
| `--port 0` | disable the video stream |
| `--hold-to-move` | robot moves only while the gesture is held (old mode) |
| `--move-timeout 20` | one-shot mode: stop by itself after 20 seconds (0 = no limit) |
| `--voice off` | no speech, dog sounds only |
| `--no-sfx` | no dog sounds, speech only |
| `--voice espeak` | pick the speech engine: `auto` (default), `piper`, `pico2wave`, `espeak` |
| `--voice-model en_US-lessac-medium` | change the Piper voice model |
| `--voice-pitch 1.5` | speech squeakiness: `1.0` normal, `1.3` cartoon dog (default), `1.5` chipmunk |

See every option: `python -m pidog_gesture --help`

**Trying it on a laptop without the robot** (needs a webcam):

```bash
pip install -r requirements.txt
python -m pidog_gesture --camera webcam --no-robot --show
```

The robot's sounds and lines are printed in the terminal, e.g. `[VOICE] *howling* "Showtime, baby!"`.

---

## Voice and personality

### Audition the voice

Plays the startup line, every command and the obstacle warning once, without the camera:

```bash
sudo .venv/bin/python -m pidog_gesture.voice --demo
sudo .venv/bin/python -m pidog_gesture.voice --demo --voice espeak
```

### Squeaky voice

By default the speech is squeaky like a cartoon dog: each line is rendered to a WAV file and played back
30% faster, which raises the pitch (the chipmunk effect). It works with every engine, Piper included.
Tune it with `--voice-pitch`:

| Value | Sounds like |
|---|---|
| `1.0` | the engine's normal voice |
| `1.2` | a bit squeaky |
| `1.3` | cartoon dog (default) |
| `1.5` | chipmunk |
| `1.7`+ | very squeaky, harder to understand |

```bash
sudo .venv/bin/python -m pidog_gesture.voice --demo --voice-pitch 1.5
sudo .venv/bin/python -m pidog_gesture --voice-pitch 1.5
```

Only the speech is shifted; the dog sounds keep their natural pitch. If the squeaky voice can't be
played, a warning is printed once and the normal voice is used.

### Picking a more cheerful voice

- **Espeak** is tuned in `voice.py` to a higher pitch and faster speed (`ESPEAK_PITCH`, `ESPEAK_SPEED`)
  so it sounds bubbly. Raise them for an even squeakier dog.
- **Piper** has no pitch control; the cheerfulness comes from the voice model and the exclamation marks in
  the lines. List the available English voices and try a few:

  ```bash
  .venv/bin/python -m pidog_gesture.voice --list-models
  sudo .venv/bin/python -m pidog_gesture.voice --demo --voice piper --voice-model <model-name>
  ```

  Then run the main program with the same `--voice-model`.

### Changing what the dog says and which sounds it makes

Edit `pidog_gesture/voice.py`:

- `COMMAND_LINES` / `EVENT_LINES`: the funny lines per command (and for startup / obstacle).
- `COMMAND_SOUNDS` / `EVENT_SOUNDS`: the dog sound played before each line. Available sounds:
  `angry`, `confused_1`, `confused_2`, `confused_3`, `growl_1`, `growl_2`, `howling`, `pant`,
  `single_bark_1`, `single_bark_2`, `snoring`, `woohoo`.

The sound and the line are played one after the other on a separate audio thread, so they never overlap
and the robot never waits for the audio.

If the robot makes no sound at all, run `robot_hat enable_speaker` or `sudo bash ~/robot-hat/i2samp.sh`
and reboot (see the official PiDog FAQ).

### Permission errors

Besides the sound effects, I2C/GPIO access can also need sudo. Use the venv's Python under sudo:

```bash
sudo ~/pidog-gesture/.venv/bin/python -m pidog_gesture
```

---

## Evaluation for your report

```bash
python -m pidog_gesture.evaluate --trials 5 --seconds 3
```

The program asks you to show each gesture 5 times (instructions appear on the video at
`http://<robot-ip>:8000` and in the terminal). Output:

- a per-gesture and total accuracy table in the terminal,
- `logs/eval_summary_*.csv`: accuracy + confusion matrix (what each gesture was read as),
- `logs/eval_frames_*.csv`: raw per-frame data,
- average detection latency (ms) and FPS.

Ideas for more tests: repeat under different lighting (bright/dim), distances (0.5 m / 1 m / 2 m) and
with different people. Every normal control session also writes a log to `logs/session_*.csv`.

## Tuning

Classification thresholds are at the top of `pidog_gesture/gesture_classifier.py`:

- `FINGER_EXTEND_RATIO` (1.15): fingertip / middle-joint distance ratio to the wrist.
  Measured on test data: straight fingers ~1.33–1.40, curled fingers ~0.66–0.87.
- `FINGER_PIP_STRAIGHT_DEG` (130°): minimum angle of a finger's middle joint.
- `THUMB_IP_STRAIGHT_DEG` and `THUMB_AWAY_RATIO`: when the thumb counts as extended.

The gesture-to-command mapping is `DEFAULT_MAPPING` in `pidog_gesture/commander.py`.
Walking and posture speeds are in the `PidogRobot` constructor (`pidog_gesture/robot.py`).

## Test status

- ✅ 50 unit tests: classifier (including the rock sign, with and without thumb), stabilizer, decision logic (one-shot and
  hold-to-move modes), trick menu (all 27 demo items, scrolling, hold-to-scroll, run, close, timeout)
  and voice (dog sound before the line, sound-only and speech-only modes, no repeated lines,
  squeaky pitch shift, menu announcements).
- ✅ MediaPipe 1.2.3 + classifier tested on real hand photos (thumbs up/down, pointing up, victory):
  all correct and stable on every frame. Tested with numpy 2.x and numpy 1.26.
- ✅ Main program tested end-to-end with a fake camera and a simulated PiDog: command sequence,
  one-shot movement, obstacle cancel, tricks, speech, MJPEG video and CSV logs all work.
- ⚠️ **Not yet verified on the real robot:** the rock sign on a real hand (only tested with synthetic
  hands so far; check it with `python -m pidog_gesture.evaluate`), the trick-menu actions on real servos (especially
  push_up, doze_off and the head actions), dog sound + speech timing, camera orientation
  (`--hflip/--vflip`), head tracking direction, walking speed and the units of `read_distance()`
  for the auto brake.
