"""
Decision logic: turns a stabilized gesture into a robot command.

Rules:
- Movement commands (forward / backward / turn) have two modes:
  * "one-shot" (default): the gesture only needs to be seen once. The robot
    keeps moving even after you lower your hand, until another gesture shows
    up (e.g. open palm = stop). As a safety net, movement stops by itself
    after `move_timeout` seconds (0 = no limit).
  * "hold-to-move" (`hold_to_move=True`): the robot moves only while the
    gesture is held. If the hand disappears / the gesture is unknown for more
    than `hand_lost_timeout` seconds, the robot stops automatically.
- Posture commands (stand / sit / lie) are sent once when the gesture changes.
- Trick commands (happy, trick) are sent once, with a `trick_cooldown` so
  they don't repeat over and over while the gesture is held.
- The rock sign 🤘 opens the trick menu (see menu.py). While the menu is open
  the gestures mean something else: point left/right scrolls, thumb up runs
  the current item, and an open palm or rock sign held for `menu_close_hold`
  seconds closes the menu. A fist is ignored inside the menu because the hand
  passes through a fist when going from pointing to thumb up. The menu also
  closes by itself after `menu_timeout` seconds without any gesture.
- Right after the menu closes, every gesture is ignored for `menu_exit_grace`
  seconds, and a gesture that was already showing then has to be shown again,
  so leaving the menu never fires a command by accident.

This module is pure Python and knows nothing about the hardware.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Union

from .gesture_classifier import Gesture
from .menu import MENU_ITEMS, MenuEvent, MenuItem


class Command(str, Enum):
    STAND = "stand"
    SIT = "sit"
    LIE = "lie"
    FORWARD = "forward"
    BACKWARD = "backward"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    HAPPY = "happy"
    TRICK = "trick"


MOVE_COMMANDS = {Command.FORWARD, Command.BACKWARD, Command.TURN_LEFT, Command.TURN_RIGHT}
POSTURE_COMMANDS = {Command.STAND, Command.SIT, Command.LIE}
TRICK_COMMANDS = {Command.HAPPY, Command.TRICK}

# Gesture -> command map. Change it here to remap gestures.
DEFAULT_MAPPING: Dict[Gesture, Command] = {
    Gesture.OPEN_PALM: Command.STAND,
    Gesture.FIST: Command.SIT,
    Gesture.THUMB_DOWN: Command.LIE,
    Gesture.POINT_UP: Command.FORWARD,
    Gesture.POINT_DOWN: Command.BACKWARD,
    Gesture.POINT_LEFT: Command.TURN_LEFT,
    Gesture.POINT_RIGHT: Command.TURN_RIGHT,
    Gesture.THUMB_UP: Command.HAPPY,
    Gesture.VICTORY: Command.TRICK,
}

MENU_GESTURE = Gesture.ROCK
# No fist here: pointing -> thumb up passes through a fist for a moment
MENU_CLOSE_GESTURES = {Gesture.OPEN_PALM, Gesture.ROCK}

# What update() can return: a regular command or a trick-menu event
Output = Union[Command, MenuEvent]


class GestureCommander:
    def __init__(
        self,
        mapping: Optional[Dict[Gesture, Command]] = None,
        hand_lost_timeout: float = 0.8,
        trick_cooldown: float = 3.0,
        hold_to_move: bool = False,
        move_timeout: float = 10.0,
        menu_items: Optional[List[MenuItem]] = None,
        scroll_repeat: float = 1.5,
        menu_timeout: float = 20.0,
        menu_close_hold: float = 0.5,
        menu_exit_grace: float = 3.0,
    ):
        self.mapping = dict(mapping or DEFAULT_MAPPING)
        self.hand_lost_timeout = hand_lost_timeout
        self.trick_cooldown = trick_cooldown
        self.hold_to_move = hold_to_move
        self.move_timeout = move_timeout
        self.menu_items = list(menu_items or MENU_ITEMS)
        self.scroll_repeat = scroll_repeat
        self.menu_timeout = menu_timeout
        self.menu_close_hold = menu_close_hold
        self.menu_exit_grace = menu_exit_grace

        self.active_move: Optional[Command] = None
        self._move_start: float = 0.0
        self._last_gesture: Gesture = Gesture.NONE
        self._gesture_since: float = 0.0     # when the current gesture started
        self._last_valid_time: float = 0.0
        self._last_trick_time: Dict[Command, float] = {}

        self.in_menu = False
        self.menu_index = 0
        self._menu_activity = 0.0
        self._menu_opened_at = 0.0
        self._last_scroll = 0.0
        self._quiet_until = -1.0             # ignore gestures until then (after the menu closes)

    def cancel_move(self) -> None:
        """Call this when the robot cancelled a move on its own (e.g. obstacle)."""
        self.active_move = None

    @property
    def current_item(self) -> MenuItem:
        return self.menu_items[self.menu_index]

    def update(self, gesture: Gesture, now: float) -> Optional[Output]:
        """
        Call once per frame with the stabilized gesture.
        Returns a new command / menu event for the robot, or None if nothing changed.
        """
        changed = gesture != self._last_gesture
        self._last_gesture = gesture
        if changed:
            self._gesture_since = now

        if self.in_menu:
            return self._update_menu(gesture, changed, now)

        if now < self._quiet_until:
            return None                      # grace period right after the menu closed

        if gesture == MENU_GESTURE and changed:
            self.in_menu = True
            self.active_move = None          # opening the menu stops any movement
            self._menu_activity = now
            self._menu_opened_at = now
            return MenuEvent("open", self.current_item, self.menu_index)

        cmd = self.mapping.get(gesture)

        if self.hold_to_move:
            if cmd is None:
                # Hand gone / unknown gesture: stop moving after the timeout
                if self.active_move and now - self._last_valid_time > self.hand_lost_timeout:
                    self.active_move = None
                    return Command.STAND
                return None
            self._last_valid_time = now
            if cmd in MOVE_COMMANDS:
                if cmd != self.active_move:
                    self.active_move = cmd
                    return cmd
                return None
        else:
            # Safety net: one-shot movement stops by itself after move_timeout
            if (self.active_move and self.move_timeout > 0 and not changed
                    and now - self._move_start > self.move_timeout):
                self.active_move = None
                return Command.STAND
            if cmd is None:
                return None          # a missing hand does not stop the movement
            if cmd in MOVE_COMMANDS:
                # Only triggered when the gesture newly appears, so that after a
                # timeout the robot doesn't immediately walk again if you're still pointing
                if changed and cmd != self.active_move:
                    self.active_move = cmd
                    self._move_start = now
                    return cmd
                return None

        # A non-movement gesture stops any movement in progress
        was_moving = self.active_move is not None
        self.active_move = None

        if cmd in POSTURE_COMMANDS:
            if changed or was_moving:
                return cmd
            return None

        if cmd in TRICK_COMMANDS:
            last = self._last_trick_time.get(cmd, -1e9)
            if changed and now - last >= self.trick_cooldown:
                self._last_trick_time[cmd] = now
                return cmd
            if was_moving:
                return Command.STAND
            return None

        return None

    def _update_menu(self, gesture: Gesture, changed: bool, now: float) -> Optional[MenuEvent]:
        if gesture not in (Gesture.NONE, Gesture.UNKNOWN):
            if changed or gesture in (Gesture.POINT_LEFT, Gesture.POINT_RIGHT):
                self._menu_activity = now
        elif now - self._menu_activity > self.menu_timeout:
            return self._close_menu(now)

        # Close only on a close gesture that started after the menu opened (so the
        # rock sign used to open it doesn't close it again) and was held long enough
        if (gesture in MENU_CLOSE_GESTURES and self._gesture_since > self._menu_opened_at
                and now - self._gesture_since >= self.menu_close_hold):
            return self._close_menu(now)

        if gesture in (Gesture.POINT_LEFT, Gesture.POINT_RIGHT):
            # Scroll once per new pointing gesture, and keep scrolling while it is held
            if changed or now - self._last_scroll >= self.scroll_repeat:
                step = 1 if gesture == Gesture.POINT_RIGHT else -1
                self.menu_index = (self.menu_index + step) % len(self.menu_items)
                self._last_scroll = now
                return MenuEvent("select", self.current_item, self.menu_index)
            return None

        if gesture == Gesture.THUMB_UP and changed:
            return MenuEvent("run", self.current_item, self.menu_index)

        return None

    def _close_menu(self, now: float) -> MenuEvent:
        self.in_menu = False
        self._quiet_until = now + self.menu_exit_grace
        return MenuEvent("close")
