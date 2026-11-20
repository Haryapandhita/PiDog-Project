"""
Tests for the gesture classifier, decision logic and voice sequencing,
using synthetic hands. No camera, MediaPipe or robot needed.

Run:  python -m unittest discover -s tests -v
"""

import math
import os
import random
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pidog_gesture.commander import Command, GestureCommander  # noqa: E402
from pidog_gesture.menu import MENU_ITEMS, MenuEvent  # noqa: E402
from pidog_gesture.gesture_classifier import (  # noqa: E402
    Gesture, GestureStabilizer, classify,
)
import tempfile  # noqa: E402
import wave  # noqa: E402

from pidog_gesture.voice import (  # noqa: E402
    COMMAND_LINES, COMMAND_SOUNDS, LinePicker, Voice, shift_wav,
)

# Hand layout in a local plane (v = across the palm, u = along the palm, z = toward the camera)
MCP = {"index": (-0.3, 1.0), "middle": (-0.1, 1.05), "ring": (0.1, 1.0), "pinky": (0.3, 0.9)}
THUMB_OUT_DIR = (-0.8, 0.6)


def make_hand(extended=(), thumb="tucked", rotate_deg=0.0, noise=0.0, seed=0):
    """Builds 21 landmarks (image coordinates, y pointing down) for a given pose."""
    rnd = random.Random(seed)
    pts = [None] * 21
    pts[0] = (0.0, 0.0, 0.0)

    # Thumb
    pts[1] = (-0.3, 0.2, 0.0)
    pts[2] = (-0.45, 0.4, 0.0)
    if thumb == "out":
        dx, dy = THUMB_OUT_DIR
        pts[3] = (-0.45 + dx * 0.4, 0.4 + dy * 0.4, 0.0)
        pts[4] = (pts[3][0] + dx * 0.35, pts[3][1] + dy * 0.35, 0.0)
    else:  # folded across the palm
        pts[3] = (-0.3, 0.6, -0.05)
        pts[4] = (-0.05, 0.65, -0.2)

    for base, name in ((5, "index"), (9, "middle"), (13, "ring"), (17, "pinky")):
        mv, mu = MCP[name]
        pts[base] = (mv, mu, 0.0)
        if name in extended:
            pts[base + 1] = (mv, mu + 0.45, 0.0)
            pts[base + 2] = (mv, mu + 0.75, 0.0)
            pts[base + 3] = (mv, mu + 1.0, 0.0)
        else:  # finger curled toward the palm
            pts[base + 1] = (mv, mu + 0.4, -0.05)
            pts[base + 2] = (mv, mu + 0.2, -0.3)
            pts[base + 3] = (mv, mu + 0.05, -0.15)

    th = math.radians(rotate_deg)
    c, s = math.cos(th), math.sin(th)
    out = []
    for v, u, z in pts:
        if noise:
            v += rnd.gauss(0, noise)
            u += rnd.gauss(0, noise)
            z += rnd.gauss(0, noise)
        X, Y = v * c - u * s, v * s + u * c       # counter-clockwise rotation
        out.append((0.5 + 0.12 * X, 0.5 - 0.12 * Y, 0.12 * z))  # to image coordinates
    return out


THUMB_ANGLE = math.degrees(math.atan2(THUMB_OUT_DIR[1], THUMB_OUT_DIR[0]))  # ~143 degrees


def g(lm):
    return classify(lm, None, aspect=1.0).gesture


class TestClassifier(unittest.TestCase):
    def test_open_palm(self):
        self.assertEqual(g(make_hand(("index", "middle", "ring", "pinky"), thumb="out")), Gesture.OPEN_PALM)

    def test_open_palm_rotated_and_noisy(self):
        for rot in (-40, -15, 20, 45):
            for seed in range(5):
                lm = make_hand(("index", "middle", "ring", "pinky"), "out", rot, noise=0.02, seed=seed)
                self.assertEqual(g(lm), Gesture.OPEN_PALM, f"rot={rot} seed={seed}")

    def test_fist(self):
        self.assertEqual(g(make_hand()), Gesture.FIST)
        for rot in (0, 90, 180, 270):
            self.assertEqual(g(make_hand(rotate_deg=rot, noise=0.02, seed=rot)), Gesture.FIST)

    def test_point_directions(self):
        cases = {0: Gesture.POINT_UP, 90: Gesture.POINT_LEFT,
                 180: Gesture.POINT_DOWN, -90: Gesture.POINT_RIGHT}
        for rot, expected in cases.items():
            self.assertEqual(g(make_hand(("index",), rotate_deg=rot)), expected, f"rot={rot}")

    def test_point_with_thumb_out_still_point(self):
        self.assertEqual(g(make_hand(("index",), thumb="out")), Gesture.POINT_UP)

    def test_victory(self):
        self.assertEqual(g(make_hand(("index", "middle"))), Gesture.VICTORY)

    def test_thumb_up_down(self):
        up_rot = 90 - THUMB_ANGLE
        down_rot = 270 - THUMB_ANGLE
        self.assertEqual(g(make_hand(thumb="out", rotate_deg=up_rot)), Gesture.THUMB_UP)
        self.assertEqual(g(make_hand(thumb="out", rotate_deg=down_rot)), Gesture.THUMB_DOWN)

    def test_thumb_sideways_is_unknown(self):
        side_rot = 0 - THUMB_ANGLE  # thumb pointing right
        self.assertEqual(g(make_hand(thumb="out", rotate_deg=side_rot)), Gesture.UNKNOWN)

    def test_rock_sign(self):
        self.assertEqual(g(make_hand(("index", "pinky"))), Gesture.ROCK)
        for rot in (-30, 20, 180):
            self.assertEqual(g(make_hand(("index", "pinky"), rotate_deg=rot, noise=0.02, seed=rot)),
                             Gesture.ROCK)

    def test_rock_sign_with_thumb_out(self):              # the 🤟 variant also counts
        self.assertEqual(g(make_hand(("index", "pinky"), thumb="out")), Gesture.ROCK)

    def test_other_finger_combos_unknown(self):
        self.assertEqual(g(make_hand(("index", "middle", "ring"))), Gesture.UNKNOWN)
        self.assertEqual(g(make_hand(("middle", "ring", "pinky"))), Gesture.UNKNOWN)
        self.assertEqual(g(make_hand(("pinky",))), Gesture.UNKNOWN)

    def test_invalid_input(self):
        self.assertEqual(g([]), Gesture.NONE)

    def test_scale_invariance(self):
        lm = make_hand(("index", "middle"))
        small = [(0.5 + (x - 0.5) * 0.3, 0.5 + (y - 0.5) * 0.3, z * 0.3) for x, y, z in lm]
        self.assertEqual(g(small), Gesture.VICTORY)


class TestStabilizer(unittest.TestCase):
    def test_glitch_ignored(self):
        s = GestureStabilizer(window=6, min_count=4)
        for _ in range(6):
            s.update(Gesture.FIST)
        self.assertEqual(s.update(Gesture.OPEN_PALM), Gesture.FIST)
        self.assertEqual(s.update(Gesture.FIST), Gesture.FIST)

    def test_switch_after_enough_frames(self):
        s = GestureStabilizer(window=6, min_count=4)
        for _ in range(6):
            s.update(Gesture.FIST)
        results = [s.update(Gesture.OPEN_PALM) for _ in range(4)]
        self.assertEqual(results[-1], Gesture.OPEN_PALM)
        self.assertEqual(results[0], Gesture.FIST)


class TestCommanderOneShot(unittest.TestCase):
    """Default mode: see a movement gesture once, the robot keeps moving."""

    def test_keeps_moving_after_hand_lowered(self):
        c = GestureCommander(move_timeout=10)
        self.assertEqual(c.update(Gesture.POINT_UP, 0.0), Command.FORWARD)
        self.assertIsNone(c.update(Gesture.POINT_UP, 0.1))
        for t in (0.5, 2.0, 5.0, 9.0):                       # hand lowered
            self.assertIsNone(c.update(Gesture.NONE, t))
        self.assertEqual(c.active_move, Command.FORWARD)

    def test_stop_with_open_palm(self):
        c = GestureCommander()
        c.update(Gesture.POINT_UP, 0.0)
        c.update(Gesture.NONE, 1.0)
        self.assertEqual(c.update(Gesture.OPEN_PALM, 2.0), Command.STAND)
        self.assertIsNone(c.active_move)

    def test_change_direction_after_hand_lowered(self):
        c = GestureCommander()
        c.update(Gesture.POINT_UP, 0.0)
        c.update(Gesture.NONE, 1.0)
        self.assertEqual(c.update(Gesture.POINT_LEFT, 2.0), Command.TURN_LEFT)

    def test_same_gesture_again_no_duplicate(self):
        c = GestureCommander()
        c.update(Gesture.POINT_UP, 0.0)
        c.update(Gesture.NONE, 1.0)
        self.assertIsNone(c.update(Gesture.POINT_UP, 2.0))   # already walking forward

    def test_timeout_stops_and_needs_new_gesture(self):
        c = GestureCommander(move_timeout=10)
        c.update(Gesture.POINT_UP, 0.0)
        self.assertIsNone(c.update(Gesture.POINT_UP, 9.9))
        self.assertEqual(c.update(Gesture.POINT_UP, 10.1), Command.STAND)
        self.assertIsNone(c.update(Gesture.POINT_UP, 10.2))  # still pointing: don't walk again
        c.update(Gesture.NONE, 11.0)
        self.assertEqual(c.update(Gesture.POINT_UP, 12.0), Command.FORWARD)

    def test_timeout_zero_means_unlimited(self):
        c = GestureCommander(move_timeout=0)
        c.update(Gesture.POINT_UP, 0.0)
        self.assertIsNone(c.update(Gesture.NONE, 1000.0))
        self.assertEqual(c.active_move, Command.FORWARD)

    def test_cancel_move_from_obstacle(self):
        c = GestureCommander()
        c.update(Gesture.POINT_UP, 0.0)
        c.update(Gesture.NONE, 1.0)
        c.cancel_move()                                      # robot stopped for an obstacle
        self.assertEqual(c.update(Gesture.POINT_UP, 2.0), Command.FORWARD)


class TestCommanderHold(unittest.TestCase):
    def test_hold_to_move_and_failsafe(self):
        c = GestureCommander(hand_lost_timeout=0.8, hold_to_move=True)
        self.assertEqual(c.update(Gesture.POINT_UP, 0.0), Command.FORWARD)
        self.assertIsNone(c.update(Gesture.POINT_UP, 0.1))          # keeps walking
        self.assertIsNone(c.update(Gesture.NONE, 0.5))              # not timed out yet
        self.assertEqual(c.update(Gesture.NONE, 1.0), Command.STAND)  # fail-safe stop
        self.assertIsNone(c.update(Gesture.NONE, 2.0))

    def test_brief_loss_keeps_moving(self):
        c = GestureCommander(hand_lost_timeout=0.8, hold_to_move=True)
        c.update(Gesture.POINT_LEFT, 0.0)
        self.assertIsNone(c.update(Gesture.UNKNOWN, 0.3))
        self.assertIsNone(c.update(Gesture.POINT_LEFT, 0.5))


class TestCommanderCommon(unittest.TestCase):
    def test_change_direction(self):
        c = GestureCommander()
        c.update(Gesture.POINT_UP, 0.0)
        self.assertEqual(c.update(Gesture.POINT_RIGHT, 0.2), Command.TURN_RIGHT)

    def test_posture_once(self):
        c = GestureCommander()
        self.assertEqual(c.update(Gesture.FIST, 0.0), Command.SIT)
        self.assertIsNone(c.update(Gesture.FIST, 0.1))
        self.assertEqual(c.update(Gesture.OPEN_PALM, 0.2), Command.STAND)

    def test_stop_while_moving(self):
        c = GestureCommander()
        c.update(Gesture.POINT_UP, 0.0)
        self.assertEqual(c.update(Gesture.OPEN_PALM, 0.3), Command.STAND)

    def test_trick_cooldown(self):
        c = GestureCommander(trick_cooldown=3.0)
        self.assertEqual(c.update(Gesture.THUMB_UP, 0.0), Command.HAPPY)
        self.assertIsNone(c.update(Gesture.THUMB_UP, 0.5))   # held: not repeated
        c.update(Gesture.NONE, 1.0)
        self.assertIsNone(c.update(Gesture.THUMB_UP, 1.5))   # still cooling down
        c.update(Gesture.NONE, 3.5)
        self.assertEqual(c.update(Gesture.THUMB_UP, 4.0), Command.HAPPY)


class TestTrickMenu(unittest.TestCase):
    DEMO_ACTIONS = ["stand", "sit", "lie", "lie_with_hands_out", "trot", "forward", "backward",
                    "turn_left", "turn_right", "doze_off", "stretch", "push_up", "shake_head",
                    "tilting_head", "wag_tail"]
    DEMO_SOUNDS = ["angry", "confused_1", "confused_2", "confused_3", "growl_1", "growl_2",
                   "howling", "pant", "single_bark_1", "single_bark_2", "snoring", "woohoo"]

    def test_menu_has_all_27_demo_items_in_order(self):
        self.assertEqual([i.name for i in MENU_ITEMS], self.DEMO_ACTIONS + self.DEMO_SOUNDS)
        self.assertTrue(all(i.kind == "sound" for i in MENU_ITEMS[15:]))

    def _open(self, c, t=0.0):
        ev = c.update(Gesture.ROCK, t)
        self.assertIsInstance(ev, MenuEvent)
        self.assertEqual(ev.kind, "open")
        return ev

    def test_open_scroll_run_close(self):
        c = GestureCommander()
        ev = self._open(c)
        self.assertEqual(ev.item.name, "stand")
        c.update(Gesture.NONE, 0.5)
        ev = c.update(Gesture.POINT_RIGHT, 1.0)
        self.assertEqual((ev.kind, ev.item.name), ("select", "sit"))
        c.update(Gesture.NONE, 1.5)
        ev = c.update(Gesture.THUMB_UP, 2.0)
        self.assertEqual((ev.kind, ev.item.name), ("run", "sit"))
        self.assertTrue(c.in_menu)                         # menu stays open after running
        self.assertIsNone(c.update(Gesture.OPEN_PALM, 3.0))   # must be held to close
        ev = c.update(Gesture.OPEN_PALM, 3.6)
        self.assertEqual(ev.kind, "close")
        self.assertFalse(c.in_menu)

    def test_rock_sign_toggles_menu(self):
        c = GestureCommander()
        self._open(c)
        self.assertIsNone(c.update(Gesture.ROCK, 1.0))     # still the opening rock sign: stays open
        c.update(Gesture.NONE, 1.5)
        self.assertIsNone(c.update(Gesture.ROCK, 2.0))
        self.assertEqual(c.update(Gesture.ROCK, 2.6).kind, "close")
        self.assertFalse(c.in_menu)

    def test_point_then_thumb_up_through_a_fist_runs_the_item(self):
        """The bug: going from pointing to thumb up passes through a fist, which closed the menu."""
        c = GestureCommander()
        self._open(c)
        c.update(Gesture.NONE, 0.5)
        c.update(Gesture.POINT_RIGHT, 1.0)                 # select "sit"
        for t in (1.5, 1.6, 1.7, 1.8, 2.0, 2.3):           # fist for 0.8 s while changing hands
            self.assertIsNone(c.update(Gesture.FIST, t))
        self.assertTrue(c.in_menu)
        ev = c.update(Gesture.THUMB_UP, 2.5)
        self.assertEqual((ev.kind, ev.item.name), ("run", "sit"))

    def test_brief_open_palm_does_not_close(self):
        c = GestureCommander(menu_close_hold=0.5)
        self._open(c)
        c.update(Gesture.OPEN_PALM, 1.0)
        c.update(Gesture.OPEN_PALM, 1.3)                   # only 0.3 s
        c.update(Gesture.THUMB_UP, 1.4)
        self.assertTrue(c.in_menu)

    def test_no_accidental_command_right_after_closing(self):
        c = GestureCommander(menu_exit_grace=1.0)
        self._open(c)
        c.update(Gesture.OPEN_PALM, 1.0)
        self.assertEqual(c.update(Gesture.OPEN_PALM, 1.6).kind, "close")
        self.assertIsNone(c.update(Gesture.THUMB_UP, 1.8))  # inside the grace period: ignored
        self.assertIsNone(c.update(Gesture.THUMB_UP, 3.0))  # still the same gesture: ignored
        c.update(Gesture.NONE, 3.5)
        self.assertEqual(c.update(Gesture.THUMB_UP, 4.0), Command.HAPPY)   # shown again: works

    def test_hold_to_keep_scrolling(self):
        c = GestureCommander(scroll_repeat=1.5)
        self._open(c)
        names = []
        for t in (1.0, 1.5, 2.0, 2.6, 3.0, 4.2):
            ev = c.update(Gesture.POINT_RIGHT, t)
            if ev:
                names.append(ev.item.name)
        self.assertEqual(names, ["sit", "lie", "lie_with_hands_out"])   # at 1.0, 2.6 and 4.2

    def test_scroll_left_wraps_to_last_item(self):
        c = GestureCommander()
        self._open(c)
        ev = c.update(Gesture.POINT_LEFT, 1.0)
        self.assertEqual(ev.item.name, "woohoo")

    def test_menu_gestures_do_not_move_the_robot(self):
        c = GestureCommander()
        self._open(c)
        for t, gest in ((1.0, Gesture.POINT_UP), (2.0, Gesture.VICTORY), (3.0, Gesture.THUMB_DOWN)):
            self.assertIsNone(c.update(gest, t))
        self.assertIsNone(c.active_move)

    def test_opening_menu_stops_movement(self):
        c = GestureCommander()
        c.update(Gesture.POINT_UP, 0.0)
        c.update(Gesture.NONE, 1.0)
        self._open(c, 2.0)
        self.assertIsNone(c.active_move)

    def test_menu_times_out(self):
        c = GestureCommander(menu_timeout=20)
        self._open(c)
        self.assertIsNone(c.update(Gesture.NONE, 10.0))
        self.assertEqual(c.update(Gesture.NONE, 21.0).kind, "close")
        self.assertIsNone(c.update(Gesture.POINT_UP, 23.0))   # within the 3 s grace: ignored
        c.update(Gesture.NONE, 24.5)
        self.assertEqual(c.update(Gesture.POINT_UP, 25.0), Command.FORWARD)   # normal again

    def test_remembers_last_item(self):
        c = GestureCommander()
        self._open(c)
        c.update(Gesture.POINT_RIGHT, 1.0)
        c.update(Gesture.OPEN_PALM, 2.0)
        self.assertEqual(c.update(Gesture.OPEN_PALM, 2.6).kind, "close")
        c.update(Gesture.NONE, 6.0)
        self.assertEqual(self._open(c, 7.0).item.name, "sit")


def write_wav(path, rate=22050, seconds=0.1):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x01" * int(rate * seconds))


class FakeTTS:
    """say() logs the text; tts() renders a short WAV file like the pidog engines do."""

    def __init__(self, log):
        self.log = log

    def say(self, text):
        self.log.append(("tts", text))

    def tts(self, text, file):
        self.log.append(("tts_file", text))
        write_wav(file)


class TestVoice(unittest.TestCase):
    def _voice(self, log, tts=True, sfx=True, pitch=1.0):
        v = Voice("off", sfx=sfx, pitch=pitch)    # no real TTS engine
        if tts:
            v._tts = FakeTTS(log)
        v.attach_sfx_player(lambda name: log.append(("sfx", name)))
        return v

    def test_every_command_has_lines_and_sounds(self):
        for cmd in Command:
            self.assertTrue(COMMAND_LINES.get(cmd), cmd)
            self.assertIn(cmd, COMMAND_SOUNDS)

    def test_dog_sound_plays_before_the_line(self):
        log = []
        v = self._voice(log)
        try:
            v.say_command(Command.FORWARD)
            v.wait_idle()
        finally:
            v.close()
        self.assertEqual([k for k, _ in log], ["sfx", "tts"])
        self.assertIn(log[0][1], COMMAND_SOUNDS[Command.FORWARD])
        self.assertIn(log[1][1], COMMAND_LINES[Command.FORWARD])

    def test_sound_effects_only_when_tts_off(self):
        log = []
        v = self._voice(log, tts=False)
        try:
            v.say_command(Command.TRICK)
            v.wait_idle()
        finally:
            v.close()
        self.assertEqual(log, [("sfx", "howling")])

    def test_no_sfx_flag(self):
        log = []
        v = self._voice(log, sfx=False)
        try:
            v.say_event("obstacle")
            v.wait_idle()
        finally:
            v.close()
        self.assertEqual([k for k, _ in log], ["tts"])

    def test_shift_wav_raises_sample_rate(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "a.wav"), os.path.join(d, "b.wav")
            write_wav(src, rate=22050)
            shift_wav(src, dst, 1.3)
            with wave.open(src, "rb") as a, wave.open(dst, "rb") as b:
                self.assertEqual(b.getframerate(), round(22050 * 1.3))
                self.assertEqual(a.readframes(a.getnframes()), b.readframes(b.getnframes()))

    def test_squeaky_speech_plays_pitched_file(self):
        log, rates = [], []

        def player(name):
            if os.path.isfile(name):            # a WAV path: record its sample rate
                with wave.open(name, "rb") as w:
                    rates.append(w.getframerate())
            log.append(("play", os.path.basename(name)))

        v = self._voice(log, pitch=1.5)
        v.attach_sfx_player(player)
        try:
            v.say_command(Command.SIT)
            v.wait_idle()
        finally:
            v.close()
        kinds = [k for k, _ in log]
        self.assertEqual(kinds, ["play", "tts_file", "play"])   # dog sound, render, pitched speech
        self.assertEqual(log[2][1], "speech_pitched.wav")
        self.assertEqual(rates, [round(22050 * 1.5)])
        self.assertNotIn("tts", kinds)                         # did not fall back to say()

    def test_pitch_one_uses_normal_voice(self):
        log = []
        v = self._voice(log, pitch=1.0)
        try:
            v.say("hello")
            v.wait_idle()
        finally:
            v.close()
        self.assertEqual(log, [("tts", "hello")])

    def test_menu_voice(self):
        log = []
        v = self._voice(log, sfx=False)            # sfx off: menu sounds must still play
        try:
            sit = MENU_ITEMS[1]
            v.say_menu(MenuEvent("select", sit, 1))
            v.wait_idle()
            v.say_menu(MenuEvent("run", MENU_ITEMS[21], 21))   # howling: a sound item
            v.wait_idle()
            v.say_menu(MenuEvent("run", MENU_ITEMS[11], 11))   # push up: an action item
            v.wait_idle()
        finally:
            v.close()
        self.assertEqual(log[0], ("tts", "Sit?"))
        self.assertEqual(log[1], ("sfx", "howling"))
        self.assertEqual(log[2][0], "tts")
        self.assertIn("push up", log[2][1])

    def test_invalid_pitch_rejected(self):
        with self.assertRaises(ValueError):
            Voice("off", pitch=5.0)

    def test_line_picker_never_repeats(self):
        p = LinePicker(seed=1)
        lines = ["a", "b", "c"]
        picks = [p.pick("k", lines) for _ in range(50)]
        self.assertTrue(all(x != y for x, y in zip(picks, picks[1:])))
        self.assertEqual(set(picks), set(lines))


if __name__ == "__main__":
    unittest.main()
