"""
Robot voice: for every command PiDog plays a real dog sound effect (bark,
growl, howl, ...) and then says a cheerful, funny line, e.g.
"*bark* Zoomies activated!" when you point up.

Sound effects come from the pidog library's built-in sounds (angry,
confused_1-3, growl_1-2, howling, pant, single_bark_1-2, snoring, woohoo).
NOTE: on PiDog the sound effects need the program to run with sudo.

Speech uses the offline TTS engines that ship with the pidog library (no
Ollama, no internet needed):
    piper     : most natural voice; the voice model downloads once on first use
    pico2wave : fairly natural, lightweight
    espeak    : lightest, robotic; tuned here to a higher pitch and faster
                speed so it sounds bubbly
"auto" tries piper -> pico2wave -> espeak in that order.

Each command has several lines and sounds, picked at random (never the same
line twice in a row), so the dog doesn't sound like a broken record.

Squeaky voice: the speech is rendered to a WAV file and played back faster
(`pitch`, default 1.3 = 30% higher and quicker), a "chipmunk" effect that
works with every engine, including Piper which has no pitch setting of its own.
Use pitch 1.0 for the engine's normal voice.

All audio runs on one dedicated thread, one clip after another, so the sound
effect and the speech never overlap and the robot never waits for audio.
If something new arrives while the dog is still talking, anything that has
not started yet is dropped (newest wins).

Audition the voice without the camera:
    sudo ~/pidog-gesture/.venv/bin/python -m pidog_gesture.voice --demo
    sudo ~/pidog-gesture/.venv/bin/python -m pidog_gesture.voice --demo --voice-pitch 1.5
    python -m pidog_gesture.voice --demo --voice espeak --no-sfx
    python -m pidog_gesture.voice --list-models
"""

from __future__ import annotations

import argparse
import os
import queue
import random
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from typing import Callable, Dict, List, Optional, Tuple

from .commander import Command

# ---------------------------------------------------------------------------
# Dialogue. Edit freely: add, remove or rewrite lines.
# Exclamation marks make Piper sound more upbeat.
# ---------------------------------------------------------------------------
COMMAND_LINES: Dict[Command, List[str]] = {
    Command.STAND: [
        "Freeze! I'm a statue now.",
        "Okay, okay, I'm stopping!",
        "Standing tall and looking fabulous!",
        "Pausing for dramatic effect.",
    ],
    Command.SIT: [
        "Sitting like a very good boy!",
        "Sit? Easy! Where's my treat?",
        "Plop! Butt on the floor.",
        "Sitting down. I deserve a snack for this!",
    ],
    Command.LIE: [
        "Nap time! Wake me up for treats.",
        "Lying down. This floor is surprisingly comfy!",
        "Belly rubs are now open!",
        "Going horizontal!",
    ],
    Command.FORWARD: [
        "Full speed ahead!",
        "Zoomies activated!",
        "Here I come, ready or not!",
        "Onward to adventure!",
    ],
    Command.BACKWARD: [
        "Beep beep! Backing up!",
        "Moonwalk mode, engaged!",
        "Reverse, reverse!",
        "Backing away very slowly...",
    ],
    Command.TURN_LEFT: [
        "Turning left! Wheee!",
        "Lefty loosey!",
        "Left it is, captain!",
        "Swinging to the left!",
    ],
    Command.TURN_RIGHT: [
        "Turning right! Wheee!",
        "Righty tighty!",
        "Right away, captain!",
        "Swinging to the right!",
    ],
    Command.HAPPY: [
        "You like me!",
        "Thumbs up? Best day ever!",
        "Tail wag level: maximum!",
        "Aww, you're my favorite human!",
    ],
    Command.TRICK: [
        "Watch this, I've been practicing!",
        "Ta-da! Big stretch!",
        "Showtime, baby!",
        "Prepare to be amazed!",
    ],
}

EVENT_LINES: Dict[str, List[str]] = {
    "startup": [
        "PiDog online! Show me your moves!",
        "Hello human! Let's play!",
        "I'm awake! Wave at me!",
    ],
    "obstacle": [
        "Whoa! Something's in my way!",
        "Oops! Almost bonked my nose!",
        "Nope, not walking into that!",
        "Hold up! Obstacle ahead!",
    ],
    # Trick menu. The current item's name is added after the "menu_open" line.
    "menu_open": [
        "Trick menu! Point to pick, thumbs up to go!",
        "Ooh, the trick menu! Pick one!",
        "Menu time! What should I do?",
    ],
    "menu_close": [
        "Menu closed. Back to normal!",
        "Okay, no more tricks for now.",
        "Trick menu, bye bye!",
    ],
}

# Said before running an action from the trick menu; {item} becomes the item name
MENU_RUN_LINES: List[str] = [
    "Here goes: {item}!",
    "{item}? You got it!",
    "Watch me {item}!",
    "One {item}, coming right up!",
]

# ---------------------------------------------------------------------------
# Dog sound effects played before each line (names of pidog's built-in sounds).
# One is picked at random from each list. Use an empty list for no sound.
# ---------------------------------------------------------------------------
COMMAND_SOUNDS: Dict[Command, List[str]] = {
    Command.STAND: ["pant"],
    Command.SIT: ["single_bark_1", "pant"],
    Command.LIE: ["snoring"],
    Command.FORWARD: ["single_bark_1", "woohoo"],
    Command.BACKWARD: ["confused_1", "confused_2", "confused_3"],
    Command.TURN_LEFT: ["single_bark_2"],
    Command.TURN_RIGHT: ["single_bark_2"],
    Command.HAPPY: ["woohoo", "single_bark_1"],
    Command.TRICK: ["howling"],
}

EVENT_SOUNDS: Dict[str, List[str]] = {
    "startup": ["howling", "woohoo"],
    "obstacle": ["growl_1", "growl_2", "angry"],
    "menu_open": ["single_bark_1"],
    "menu_close": ["pant"],
}

# Espeak tuning for a cheerful sound (pitch 0-99, speed 80-260 wpm, amplitude 0-200)
ESPEAK_PITCH = 75
ESPEAK_SPEED = 165
ESPEAK_AMP = 120

# Squeakiness of the speech: playback speed factor (1.0 = normal voice).
# 1.2 = a bit squeaky, 1.3 = cartoon dog, 1.5 = chipmunk, above 1.7 gets hard to understand.
DEFAULT_PITCH = 1.3
MIN_PITCH, MAX_PITCH = 0.5, 2.0

ENGINES = ("auto", "piper", "pico2wave", "espeak", "off")


def shift_wav(src: str, dst: str, factor: float) -> None:
    """
    Writes `src` to `dst` with its sample rate multiplied by `factor`.
    Played back, the audio is `factor` times higher in pitch and faster
    (the classic chipmunk effect). The samples themselves are untouched.
    """
    with wave.open(src, "rb") as r:
        params = r.getparams()
        frames = r.readframes(params.nframes)
    with wave.open(dst, "wb") as w:
        w.setnchannels(params.nchannels)
        w.setsampwidth(params.sampwidth)
        w.setframerate(int(round(params.framerate * factor)))
        w.writeframes(frames)

# ("sfx", sound_name)   dog sound effect, skipped when sfx is off
# ("sound", sound_name) a sound the user explicitly picked in the trick menu (always played)
# ("tts", text)         speech
Clip = Tuple[str, str]


class LinePicker:
    """Picks a random item per key, never repeating the previous one."""

    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)
        self._last: Dict[object, str] = {}

    def pick(self, key: object, items: List[str]) -> str:
        if not items:
            return ""
        options = [i for i in items if i != self._last.get(key)] or items
        item = self._rng.choice(options)
        self._last[key] = item
        return item


class Voice:
    """
    engine      : TTS engine, see ENGINES ("off" = no speech, sound effects only)
    piper_model : Piper voice model name
    sfx         : play dog sound effects (needs attach_sfx_player())
    pitch       : speech squeakiness, playback speed factor (1.0 = normal voice)
    """

    def __init__(self, engine: str = "auto", piper_model: str = "en_US-amy-low", sfx: bool = True,
                 pitch: float = DEFAULT_PITCH):
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")
        if not MIN_PITCH <= pitch <= MAX_PITCH:
            raise ValueError(f"pitch must be between {MIN_PITCH} and {MAX_PITCH}")
        self.engine_name = "off"
        self._tts = None
        self.sfx = sfx
        self.pitch = pitch
        self._sfx_player: Optional[Callable[[str], None]] = None
        self._sfx_warned = False
        self._pitch_warned = False
        self._tmpdir = tempfile.mkdtemp(prefix="pidog_voice_")
        self._lines = LinePicker()
        self._sounds = LinePicker()
        if engine != "off":
            order = ("piper", "pico2wave", "espeak") if engine == "auto" else (engine,)
            for name in order:
                try:
                    self._tts = self._create(name, piper_model)
                    self.engine_name = name
                    break
                except Exception as e:
                    print(f"[WARN] TTS engine '{name}' unavailable: {e}")
        print(f"[INFO] Voice (TTS): {self.engine_name} | pitch: {pitch:g} | "
              f"dog sound effects: {'on' if sfx else 'off'}")

        self._queue: "queue.Queue[List[Clip]]" = queue.Queue()
        self._stop = threading.Event()
        self._busy = threading.Event()
        self._thread = threading.Thread(target=self._run, name="audio", daemon=True)
        self._thread.start()

    @staticmethod
    def _create(name: str, piper_model: str):
        if name == "piper":
            from pidog.tts import Piper
            tts = Piper()
            tts.set_model(piper_model)
            return tts
        if name == "pico2wave":
            from pidog.tts import Pico2Wave
            tts = Pico2Wave()
            tts.set_lang("en-US")
            return tts
        if name == "espeak":
            from pidog.tts import Espeak
            tts = Espeak()
            tts.set_pitch(ESPEAK_PITCH)
            tts.set_speed(ESPEAK_SPEED)
            tts.set_amp(ESPEAK_AMP)
            return tts
        raise ValueError(name)

    def attach_sfx_player(self, player: Callable[[str], None]) -> None:
        """
        player(name_or_path) must play a pidog sound name or an audio file path and
        block until it finishes (Pidog.speak_block does both). It is also used to play
        the pitch-shifted speech, so it is worth attaching even with sfx=False.
        """
        self._sfx_player = player

    @property
    def tts_enabled(self) -> bool:
        return self._tts is not None

    @property
    def sfx_enabled(self) -> bool:
        return self.sfx and self._sfx_player is not None

    @property
    def enabled(self) -> bool:
        return self.tts_enabled or self.sfx_enabled

    # ---------------------------------------------------------------- public
    def say(self, text: str) -> None:
        self._enqueue([("tts", text)])

    def say_command(self, cmd: Command) -> None:
        self._enqueue([
            ("sfx", self._sounds.pick(cmd, COMMAND_SOUNDS.get(cmd, []))),
            ("tts", self._lines.pick(cmd, COMMAND_LINES.get(cmd, []))),
        ])

    def say_event(self, event: str) -> None:
        """event: 'startup' or 'obstacle' (see EVENT_LINES / EVENT_SOUNDS)."""
        self._enqueue([
            ("sfx", self._sounds.pick(event, EVENT_SOUNDS.get(event, []))),
            ("tts", self._lines.pick(event, EVENT_LINES.get(event, []))),
        ])

    def say_menu(self, event) -> None:
        """Speaks a trick-menu event (a menu.MenuEvent)."""
        item = event.item
        if event.kind == "open":
            line = self._lines.pick("menu_open", EVENT_LINES["menu_open"])
            self._enqueue([
                ("sfx", self._sounds.pick("menu_open", EVENT_SOUNDS["menu_open"])),
                ("tts", f"{line} {item.label}?" if item else line),
            ])
        elif event.kind == "select" and item:
            self._enqueue([("tts", f"{item.label}?")])
        elif event.kind == "run" and item:
            if item.kind == "sound":
                self._enqueue([("sound", item.name)])
            else:
                line = self._lines.pick("menu_run", MENU_RUN_LINES)
                self._enqueue([("tts", line.format(item=item.label.lower()))])
        elif event.kind == "close":
            self.say_event("menu_close")

    def wait_idle(self, timeout: float = 30.0) -> None:
        """Blocks until everything queued so far has been played."""
        end = time.monotonic() + timeout
        time.sleep(0.05)
        while (self._busy.is_set() or not self._queue.empty()) and time.monotonic() < end:
            time.sleep(0.05)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    # -------------------------------------------------------------- internals
    def _enqueue(self, clips: List[Clip]) -> None:
        clips = [(kind, value) for kind, value in clips if value and self._can_play(kind)]
        if not clips:
            return
        try:  # drop whatever has not started yet
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._queue.put(clips)

    def _can_play(self, kind: str) -> bool:
        if kind == "tts":
            return self.tts_enabled
        if kind == "sound":
            return self._sfx_player is not None
        return self.sfx_enabled

    def _play(self, kind: str, value: str) -> None:
        if kind in ("sfx", "sound"):
            try:
                self._sfx_player(value)
            except Exception as e:
                if not self._sfx_warned:   # warn once, keep talking
                    self._sfx_warned = True
                    print(f"[WARN] dog sound effect failed ({e}). "
                          f"PiDog sound effects need sudo, see the README.")
        else:
            if abs(self.pitch - 1.0) > 1e-3 and self._speak_pitched(value):
                return
            try:
                self._tts.say(value)
            except Exception as e:
                print(f"[WARN] TTS failed to speak: {e}")

    def _speak_pitched(self, text: str) -> bool:
        """Renders the speech to WAV, shifts its pitch and plays it. False = fall back to say()."""
        player = self._file_player()
        if player is None or not hasattr(self._tts, "tts"):
            self._warn_pitch("no way to play a WAV file (no robot audio and no 'aplay')")
            return False
        raw = os.path.join(self._tmpdir, "speech_raw.wav")
        out = os.path.join(self._tmpdir, "speech_pitched.wav")
        try:
            self._tts.tts(text, raw)
            shift_wav(raw, out, self.pitch)
            player(out)
            return True
        except Exception as e:
            self._warn_pitch(str(e))
            return False

    def _file_player(self) -> Optional[Callable[[str], None]]:
        if self._sfx_player is not None:
            return self._sfx_player
        aplay = shutil.which("aplay")
        if aplay:
            return lambda path: subprocess.run([aplay, "-q", path], check=True)
        return None

    def _warn_pitch(self, reason: str) -> None:
        if not self._pitch_warned:   # warn once, then use the normal voice
            self._pitch_warned = True
            print(f"[WARN] squeaky voice unavailable ({reason}); using the normal voice.")

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                clips = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._busy.set()
            try:
                for kind, value in clips:
                    if self._stop.is_set() or not self._queue.empty():
                        break          # something newer arrived: skip the rest
                    self._play(kind, value)
            finally:
                self._busy.clear()


class PrintVoice(Voice):
    """Stand-in for testing on a laptop: prints the audio instead of playing it."""

    def __init__(self):  # noqa: deliberately skips Voice.__init__
        self.engine_name = "print"
        self.sfx = True
        self.pitch = 1.0
        self._tts = True
        self._sfx_player = print
        self._lines = LinePicker()
        self._sounds = LinePicker()

    def _enqueue(self, clips: List[Clip]) -> None:
        parts = [f"\"{v}\"" if k == "tts" else f"*{v}*" for k, v in clips if v]
        if parts:
            print("[VOICE] " + " ".join(parts))

    def wait_idle(self, timeout: float = 30.0) -> None:
        pass

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Small CLI to audition the voice, sounds and dialogue
# ---------------------------------------------------------------------------
def _cli() -> None:
    p = argparse.ArgumentParser(description="Audition PiDog's voice, sounds and dialogue")
    p.add_argument("--voice", default="auto", choices=ENGINES)
    p.add_argument("--voice-model", default="en_US-amy-low", help="Piper voice model")
    p.add_argument("--no-sfx", action="store_true", help="no dog sound effects")
    p.add_argument("--voice-pitch", type=float, default=DEFAULT_PITCH,
                   help=f"speech squeakiness, 1.0 = normal (default {DEFAULT_PITCH})")
    p.add_argument("--demo", action="store_true", help="play every command once")
    p.add_argument("--list-models", action="store_true", help="list English Piper voice models")
    args = p.parse_args()

    if args.list_models:
        from pidog.tts import Piper
        tts = Piper()
        for country in ("en_us", "en_gb"):
            try:
                print(f"{country}: {', '.join(tts.available_models(country))}")
            except Exception as e:
                print(f"{country}: could not list models ({e})")
        return

    voice = Voice(args.voice, args.voice_model, sfx=not args.no_sfx, pitch=args.voice_pitch)
    dog = None
    if voice.sfx or abs(voice.pitch - 1.0) > 1e-3:
        try:
            from pidog import Pidog
            print("[INFO] Starting PiDog for audio playback (the servos will initialize) ...")
            dog = Pidog()
            voice.attach_sfx_player(lambda name: dog.speak_block(name, volume=80))
        except Exception as e:
            print(f"[WARN] sound effects unavailable: {e}")

    if not voice.enabled:
        voice.close()
        voice = PrintVoice()

    items = [("startup", None)] + [(None, c) for c in COMMAND_LINES] + [("obstacle", None)]
    try:
        for event, cmd in items:
            print(f"--- {event or cmd.value}")
            if event:
                voice.say_event(event)
            else:
                voice.say_command(cmd)
            voice.wait_idle()      # let each item play in full before the next one
            time.sleep(0.5)
    finally:
        voice.close()
        if dog is not None:
            dog.close()


if __name__ == "__main__":
    _cli()
