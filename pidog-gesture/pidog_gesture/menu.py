"""
Trick menu: every action and sound from SunFounder's function demonstration
(27 items), reachable with just a few gestures.

    🤘 rock sign      open / close the menu (index + pinky up, middle + ring down)
    👉 point right    next item      (hold to keep scrolling)
    👈 point left     previous item  (hold to keep scrolling)
    👍 thumb up       do the current item
    ✋ / 🤘 (hold)     close the menu (a fist is ignored inside the menu)

Speeds and head pitches match SunFounder's 2_function_demonstration.py; the
repeat counts are shorter (the demo repeats everything 10 times).

This module is pure Python and knows nothing about the hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class MenuItem:
    name: str                 # pidog action or sound name
    label: str                # what the dog announces when you scroll to it
    kind: str                 # "posture" | "move" | "legs" | "head" | "tail" | "sound"
    steps: int = 1            # repeat count passed to do_action
    speed: int = 50
    head_pitch: Optional[int] = None   # head pitch before the action (None = keep current)
    posture: Optional[str] = None      # posture the robot ends in ("stand" / "sit" / "lie")


MENU_ITEMS: List[MenuItem] = [
    # --- actions (1-15 in the demo) -------------------------------------------
    MenuItem("stand", "Stand", "posture", speed=50, head_pitch=0, posture="stand"),
    MenuItem("sit", "Sit", "posture", speed=50, head_pitch=-30, posture="sit"),
    MenuItem("lie", "Lie down", "posture", speed=20, head_pitch=0, posture="lie"),
    MenuItem("lie_with_hands_out", "Lie with hands out", "posture", speed=20, head_pitch=0, posture="lie"),
    MenuItem("trot", "Trot", "move", steps=4, speed=95, head_pitch=0, posture="stand"),
    MenuItem("forward", "Forward", "move", steps=4, speed=98, head_pitch=0, posture="stand"),
    MenuItem("backward", "Backward", "move", steps=4, speed=98, head_pitch=0, posture="stand"),
    MenuItem("turn_left", "Turn left", "move", steps=3, speed=98, head_pitch=0, posture="stand"),
    MenuItem("turn_right", "Turn right", "move", steps=3, speed=98, head_pitch=0, posture="stand"),
    MenuItem("doze_off", "Doze off", "legs", steps=3, speed=90, head_pitch=-30, posture="lie"),
    MenuItem("stretch", "Stretch", "legs", steps=1, speed=20, head_pitch=20, posture="stand"),
    MenuItem("push_up", "Push up", "legs", steps=2, speed=50, head_pitch=-30, posture="stand"),
    MenuItem("shake_head", "Shake head", "head", steps=2, speed=90),
    MenuItem("tilting_head", "Tilt head", "head", steps=2, speed=60),
    MenuItem("wag_tail", "Wag tail", "tail", steps=8, speed=100),
    # --- sound effects (16-27 in the demo) ------------------------------------
    MenuItem("angry", "Angry", "sound"),
    MenuItem("confused_1", "Confused one", "sound"),
    MenuItem("confused_2", "Confused two", "sound"),
    MenuItem("confused_3", "Confused three", "sound"),
    MenuItem("growl_1", "Growl one", "sound"),
    MenuItem("growl_2", "Growl two", "sound"),
    MenuItem("howling", "Howling", "sound"),
    MenuItem("pant", "Pant", "sound"),
    MenuItem("single_bark_1", "Bark one", "sound"),
    MenuItem("single_bark_2", "Bark two", "sound"),
    MenuItem("snoring", "Snoring", "sound"),
    MenuItem("woohoo", "Woohoo", "sound"),
]


@dataclass(frozen=True)
class MenuEvent:
    kind: str                      # "open" | "select" | "run" | "close"
    item: Optional[MenuItem] = None
    index: int = 0

    @property
    def value(self) -> str:        # same shape as Command.value, for logs and the overlay
        if self.item is None:
            return f"menu_{self.kind}"
        return f"menu_{self.kind}:{self.item.name}"
