"""
Execution layer for the PiDog hardware.

Every call into the `pidog` library happens on ONE worker thread, so the
camera loop is never blocked by long robot motions (sitting, tricks, ...),
and no two threads ever drive the servos at the same time.

The camera loop only needs to call:
    robot.submit(Command.FORWARD)          # newest command wins
    robot.set_head_target_from_hand(x, y)  # hand position (0..1) for head tracking

When `pidog` is not available (e.g. running on a laptop), use `MockRobot`,
which just prints the commands to the terminal.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional, Union

from .commander import MOVE_COMMANDS, Command
from .menu import MenuEvent, MenuItem
from .voice import Voice

Output = Union[Command, MenuEvent]

# RGB light color per command (visual feedback for the user)
COMMAND_COLORS = {
    Command.STAND: "white",
    Command.SIT: "blue",
    Command.LIE: "magenta",
    Command.FORWARD: "green",
    Command.BACKWARD: "yellow",
    Command.TURN_LEFT: "cyan",
    Command.TURN_RIGHT: "cyan",
    Command.HAPPY: "pink",
    Command.TRICK: "pink",
}


class BaseRobot:
    def start(self) -> None: ...
    def submit(self, cmd: Command) -> None: ...
    def set_head_target_from_hand(self, x: Optional[float], y: Optional[float]) -> None: ...
    def set_status_light(self, hand_visible: bool) -> None: ...
    def close(self) -> None: ...

    def pop_move_cancelled(self) -> bool:
        """Returns True once if the robot cancelled a move on its own (e.g. obstacle)."""
        return False

    @property
    def last_event(self) -> str:
        return ""


class MockRobot(BaseRobot):
    """Stand-in robot for testing on a laptop."""

    def __init__(self, voice: Optional[Voice] = None) -> None:
        self._event = "mock: idle"
        self.voice = voice

    def start(self) -> None:
        if self.voice:
            self.voice.say_event("startup")

    def submit(self, cmd: Output) -> None:
        self._event = f"mock: {cmd.value}"
        print(f"[ROBOT] -> {cmd.value}")
        if self.voice:
            if isinstance(cmd, MenuEvent):
                self.voice.say_menu(cmd)
            else:
                self.voice.say_command(cmd)

    @property
    def last_event(self) -> str:
        return self._event

    def close(self) -> None:
        if self.voice:
            self.voice.close()


class PidogRobot(BaseRobot):
    def __init__(
        self,
        walk_speed: int = 98,
        turn_speed: int = 98,
        posture_speed: int = 70,
        head_tracking: bool = True,
        obstacle_cm: float = 20.0,
        volume: int = 80,
        voice: Optional[Voice] = None,
        cancel_on_obstacle: bool = True,
    ):
        from pidog import Pidog  # imported here so other modules work without pidog

        self.dog = Pidog(head_init_angles=[0, 0, 0])
        self.volume = volume
        # All audio (dog sound effects + speech) goes through the Voice object,
        # which plays the clips one after another on its own thread
        self.voice = voice
        if self.voice is not None:
            self.voice.attach_sfx_player(lambda name: self.dog.speak_block(name, volume=self.volume))
        self.walk_speed = walk_speed
        self.turn_speed = turn_speed
        self.posture_speed = posture_speed
        self.head_tracking = head_tracking
        self.obstacle_cm = obstacle_cm
        self.cancel_on_obstacle = cancel_on_obstacle
        self._move_cancelled = False

        self._queue: "queue.Queue[Output]" = queue.Queue()
        self.in_menu = False
        self._head_pitch = 0          # head pitch set by trick-menu actions
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pidog-worker", daemon=True)

        self.posture = "unknown"
        self.current_move: Optional[Command] = None
        self._event = "idle"
        self._obstacle_warned = False

        # Head tracking
        self._hand_lock = threading.Lock()
        self._hand_xy: Optional[tuple] = None
        self.yaw = 0.0
        self.pitch = 0.0
        self._last_head_cmd = 0.0
        self._light_state: Optional[str] = None
        self._hand_visible = False

    # ------------------------------------------------------------------ API
    def start(self) -> None:
        self._do_posture(Command.STAND)
        self._light("white", style="breath")
        if self.voice:
            self.voice.say_event("startup")
        self._thread.start()

    def submit(self, cmd: Output) -> None:
        # Drop old commands that have not run yet: newest command wins
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._queue.put(cmd)

    def set_head_target_from_hand(self, x: Optional[float], y: Optional[float]) -> None:
        with self._hand_lock:
            self._hand_xy = None if x is None or y is None else (x, y)

    def set_status_light(self, hand_visible: bool) -> None:
        # Only stores the state; the worker thread updates the light
        self._hand_visible = hand_visible

    def pop_move_cancelled(self) -> bool:
        if self._move_cancelled:
            self._move_cancelled = False
            return True
        return False

    @property
    def last_event(self) -> str:
        return self._event

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3)
        if self.voice:
            self.voice.close()
        try:
            self.dog.rgb_strip.close()
        except Exception:
            pass
        self.dog.close()

    # ------------------------------------------------------------ internals
    def _light(self, color: str, style: str = "breath", bps: float = 1.0) -> None:
        try:
            self.dog.rgb_strip.set_mode(style=style, color=color, bps=bps, brightness=0.8)
        except Exception as e:  # lights are not critical
            print(f"[WARN] rgb_strip: {e}")

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                cmd = self._queue.get(timeout=0.05)
                self._execute(cmd)
            except queue.Empty:
                pass
            except Exception as e:
                print(f"[ERROR] worker: {e}")

            if self.current_move is not None:
                self._continue_move()
            else:
                self._update_idle_light()
                if self.head_tracking and self.posture in ("stand", "sit"):
                    self._update_head()

    def _update_idle_light(self) -> None:
        # While idle: "listen" light when a hand is visible, "breath" otherwise
        if self.in_menu:
            state = "menu"
            if state != self._light_state:
                self._light_state = state
                self._light("yellow", style="listen", bps=1.0)
            return
        state = "listen" if self._hand_visible else "idle"
        if state != self._light_state:
            self._light_state = state
            if self._hand_visible:
                self._light("cyan", style="listen", bps=1.5)
            else:
                self._light("white", style="breath", bps=0.6)

    def _execute(self, cmd: Output) -> None:
        if isinstance(cmd, MenuEvent):
            self._execute_menu(cmd)
            return
        self._event = cmd.value
        print(f"[ROBOT] -> {cmd.value}")
        if self.voice:
            self.voice.say_command(cmd)   # e.g. *bark* "Zoomies activated!"

        if cmd in MOVE_COMMANDS:
            if self.posture != "stand":
                self._do_posture(Command.STAND)
            self._center_head()
            self.current_move = cmd
            self._obstacle_warned = False
            self._light_state = None
            self._light(COMMAND_COLORS[cmd], style="boom", bps=2)
            return

        # Every other command stops the current movement first
        if self.current_move is not None:
            self.current_move = None
            self.dog.legs_stop()

        if cmd in (Command.STAND, Command.SIT, Command.LIE):
            self._light_state = None
            self._light(COMMAND_COLORS[cmd], style="breath")
            self._do_posture(cmd)
        elif cmd == Command.HAPPY:
            self._light_state = None
            self._light("pink", style="bark", bps=2)
            self.dog.do_action("wag_tail", step_count=8, speed=100)
            self.dog.wait_tail_done()
        elif cmd == Command.TRICK:
            self._light_state = None
            self._light("pink", style="boom", bps=2)
            if self.posture != "stand":
                self._do_posture(Command.STAND)
            self.dog.do_action("stretch", speed=60)
            self.dog.wait_legs_done()
            self.dog.do_action("wag_tail", step_count=6, speed=100)
            self._do_posture(Command.STAND)

    # ------------------------------------------------------------ trick menu
    def _execute_menu(self, ev: MenuEvent) -> None:
        self._event = ev.value
        print(f"[ROBOT] -> {ev.value}")
        if self.voice:
            self.voice.say_menu(ev)

        if ev.kind == "open":
            self.in_menu = True
            self._light_state = None
            if self.current_move is not None:     # the menu stops any movement
                self.current_move = None
                self.dog.legs_stop()
                self._do_posture(Command.STAND)
        elif ev.kind == "close":
            self.in_menu = False
            self._light_state = None
        elif ev.kind == "run" and ev.item is not None:
            self._run_item(ev.item)

    def _run_item(self, item: MenuItem) -> None:
        """Runs one trick-menu item, mirroring SunFounder's function demonstration."""
        if item.kind == "sound":
            return                                 # the Voice object plays it

        if item.kind in ("move", "legs") and self.posture != "stand" and item.name != "doze_off":
            self._do_posture(Command.STAND)        # the demo also stands up before walking

        if item.name in ("forward", "trot") and self.obstacle_cm > 0:
            try:
                d = self.dog.read_distance()
            except Exception:
                d = -1
            if 0 < d < self.obstacle_cm:
                print(f"[ROBOT] obstacle at {d:.0f} cm, {item.name} skipped")
                self._light("red", style="bark", bps=3)
                if self.voice:
                    self.voice.say_event("obstacle")
                return

        if item.head_pitch is not None:
            self._head_pitch = item.head_pitch
            self.dog.head_move_raw([[0, 0, self._head_pitch]], immediately=False, speed=60)

        self._light("pink", style="boom", bps=2)
        self.dog.do_action(item.name, step_count=item.steps, speed=item.speed,
                           pitch_comp=self._head_pitch)
        if item.kind == "head":
            self.dog.wait_head_done()
        elif item.kind == "tail":
            self.dog.wait_tail_done()
        else:
            self.dog.wait_legs_done()

        if item.posture:
            self.posture = item.posture
        if item.name in ("stretch", "push_up"):
            self._do_posture(Command.STAND)        # end in a normal standing pose
        if item.kind == "head":
            self._center_head()
        self.yaw, self.pitch = 0.0, 0.0            # restart head tracking from center
        self._light_state = None

    def _do_posture(self, cmd: Command) -> None:
        name = cmd.value  # "stand" / "sit" / "lie"
        self.dog.do_action(name, speed=self.posture_speed)
        self.dog.wait_legs_done()
        self.posture = name

    def _continue_move(self) -> None:
        cmd = self.current_move
        # Distance sensor: don't crash into things while walking forward
        if cmd == Command.FORWARD and self.obstacle_cm > 0:
            try:
                d = self.dog.read_distance()
            except Exception:
                d = -1
            if 0 < d < self.obstacle_cm:
                if not self._obstacle_warned:
                    self._obstacle_warned = True
                    self._event = f"obstacle at {d:.0f} cm, stopped"
                    print(f"[ROBOT] obstacle at {d:.0f} cm, forward cancelled")
                    self.dog.legs_stop()
                    self._light("red", style="bark", bps=3)
                    if self.voice:
                        self.voice.say_event("obstacle")
                    if self.cancel_on_obstacle:
                        # One-shot mode: cancel the move completely so the robot does
                        # not start walking again by itself once the obstacle is gone
                        self.current_move = None
                        self._move_cancelled = True
                        self._light_state = None
                        self._do_posture(Command.STAND)
                return
            self._obstacle_warned = False

        if self.dog.is_legs_done():
            speed = self.walk_speed if cmd in (Command.FORWARD, Command.BACKWARD) else self.turn_speed
            self.dog.do_action(cmd.value, step_count=1, speed=speed)

    def _center_head(self) -> None:
        self.yaw, self.pitch = 0.0, 0.0
        self.dog.head_move([[0, 0, 0]], immediately=True, speed=80)

    def _update_head(self) -> None:
        """Head follows the hand position (simple proportional control)."""
        now = time.monotonic()
        if now - self._last_head_cmd < 0.08:   # max ~12 Hz
            return
        with self._hand_lock:
            hand = self._hand_xy
        if hand is None:
            return
        ex, ey = hand[0] - 0.5, hand[1] - 0.5   # error from frame center
        dead = 0.08
        new_yaw, new_pitch = self.yaw, self.pitch
        # Hand on the right of the image -> yaw decreases; hand low -> pitch decreases
        # (same convention as SunFounder's face tracking example)
        if abs(ex) > dead:
            new_yaw -= ex * 12.0
        if abs(ey) > dead:
            new_pitch -= ey * 10.0
        new_yaw = max(-60.0, min(60.0, new_yaw))
        new_pitch = max(-30.0, min(25.0, new_pitch))
        if abs(new_yaw - self.yaw) < 0.5 and abs(new_pitch - self.pitch) < 0.5:
            return
        self.yaw, self.pitch = new_yaw, new_pitch
        pitch_comp = -40 if self.posture == "sit" else 0
        self.dog.head_move([[self.yaw, 0, self.pitch]], pitch_comp=pitch_comp,
                           immediately=True, speed=100)
        self._last_head_cmd = now
