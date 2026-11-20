"""
PiDog Gesture Control - main program.

Examples:
    # on the robot (Raspberry Pi 5); watch the video at http://<robot-ip>:8000
    python -m pidog_gesture

    # on a laptop with a webcam, no robot, show a window
    python -m pidog_gesture --camera webcam --no-robot --show
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime

from .commander import GestureCommander
from .gesture_classifier import Gesture, GestureStabilizer, classify


def parse_args():
    p = argparse.ArgumentParser(description="Control PiDog with hand gestures")
    p.add_argument("--camera", default="pi", help="'pi' (Picamera2) or 'webcam' / 'webcam:1'")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--hflip", action="store_true", help="flip the image horizontally")
    p.add_argument("--vflip", action="store_true", help="flip the image vertically")
    p.add_argument("--no-robot", action="store_true", help="don't move the robot (test mode)")
    p.add_argument("--no-head-track", action="store_true", help="disable head following the hand")
    p.add_argument("--obstacle-cm", type=float, default=20.0,
                   help="auto-stop distance when walking forward (0 = off)")
    p.add_argument("--port", type=int, default=8000, help="video stream port (0 = off)")
    p.add_argument("--show", action="store_true", help="show an OpenCV window (needs a display)")
    p.add_argument("--min-confidence", type=float, default=0.6)
    p.add_argument("--window", type=int, default=6, help="number of frames for the stabilizer")
    p.add_argument("--min-count", type=int, default=4, help="minimum occurrences within the window")
    p.add_argument("--log-dir", default="logs", help="CSV log folder (empty to disable)")
    p.add_argument("--voice", default="auto", choices=["auto", "piper", "pico2wave", "espeak", "off"],
                   help="robot voice engine (default auto: piper -> pico2wave -> espeak)")
    p.add_argument("--voice-model", default="en_US-amy-low", help="Piper voice model")
    p.add_argument("--no-sfx", action="store_true",
                   help="no dog sound effects (bark, growl, howl, ...); speech only")
    p.add_argument("--voice-pitch", type=float, default=1.3,
                   help="speech squeakiness: 1.0 = normal, 1.3 = cartoon dog (default), 1.5 = chipmunk")
    p.add_argument("--hold-to-move", action="store_true",
                   help="robot moves only while the gesture is held (default: one-shot, keeps moving)")
    p.add_argument("--move-timeout", type=float, default=10.0,
                   help="one-shot mode: stop by itself after N seconds (0 = no limit)")
    return p.parse_args()


def main():
    args = parse_args()

    # Heavy / hardware imports happen here
    from .camera import open_camera
    from .hand_tracker import HandTracker
    from .preview import MJPEGServer, draw_overlay
    from .robot import MockRobot, PidogRobot
    from .voice import PrintVoice, Voice

    print("[INFO] Setting up camera ...")
    cam = open_camera(args.camera, args.width, args.height, args.hflip, args.vflip)
    print("[INFO] Setting up MediaPipe ...")
    tracker = HandTracker(min_confidence=args.min_confidence)

    print("[INFO] Setting up voice ...")
    voice = Voice(args.voice, args.voice_model, sfx=not args.no_sfx, pitch=args.voice_pitch)

    if args.no_robot:
        # No robot = no dog sounds, and on a laptop no pidog TTS either: print the audio
        if not voice.tts_enabled and args.voice != "off":
            voice.close()
            voice = PrintVoice()
        robot = MockRobot(voice=voice)
    else:
        print("[INFO] Setting up PiDog ...")
        robot = PidogRobot(head_tracking=not args.no_head_track, obstacle_cm=args.obstacle_cm,
                           voice=voice, cancel_on_obstacle=not args.hold_to_move)
    robot.start()

    server = None
    if args.port:
        server = MJPEGServer(args.port)
        server.start()
        print(f"[INFO] Video: open http://<robot-ip>:{args.port} in a browser")

    log_writer = log_file = None
    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)
        path = os.path.join(args.log_dir, datetime.now().strftime("session_%Y%m%d_%H%M%S.csv"))
        log_file = open(path, "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["time_s", "raw_gesture", "stable_gesture", "command",
                             "hand_score", "direction_deg", "latency_ms", "fps"])
        print(f"[INFO] Log: {path}")

    stabilizer = GestureStabilizer(args.window, args.min_count)
    commander = GestureCommander(hold_to_move=args.hold_to_move, move_timeout=args.move_timeout)
    print(f"[INFO] Movement mode: {'hold-to-move' if args.hold_to_move else 'one-shot (keeps moving)'}")
    aspect = args.width / args.height
    fps = 0.0
    t_start = t_prev = time.monotonic()

    print("[INFO] Ready! Show your hand to the camera. Ctrl+C to quit.")
    try:
        while True:
            frame = cam.read()
            t0 = time.monotonic()
            hand = tracker.process(frame)

            if hand:
                c = classify(hand.image_landmarks, hand.world_landmarks, aspect)
                raw = c.gesture
                cx, cy = hand.image_landmarks[9][0], hand.image_landmarks[9][1]
                robot.set_head_target_from_hand(cx, cy)
            else:
                c = None
                raw = Gesture.NONE
                robot.set_head_target_from_hand(None, None)
            robot.set_status_light(hand is not None)

            stable = stabilizer.update(raw)
            now = time.monotonic()
            if robot.pop_move_cancelled():      # robot stopped by itself (obstacle)
                commander.cancel_move()
            cmd = commander.update(stable, now)
            if cmd is not None:
                robot.submit(cmd)

            latency_ms = (now - t0) * 1000
            dt = now - t_prev
            t_prev = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            if log_writer:
                log_writer.writerow([
                    f"{now - t_start:.3f}", raw.value, stable.value, cmd.value if cmd else "",
                    f"{hand.score:.2f}" if hand else "",
                    f"{c.direction_deg:.0f}" if c and c.direction_deg is not None else "",
                    f"{latency_ms:.1f}", f"{fps:.1f}",
                ])

            if server or args.show:
                lines = [
                    f"gesture: {stable.value}  (raw: {raw.value})",
                    f"robot: {robot.last_event}",
                    f"{fps:.1f} FPS  |  {latency_ms:.0f} ms",
                ]
                if commander.in_menu:
                    n = len(commander.menu_items)
                    lines.append(f"MENU {commander.menu_index + 1}/{n}: {commander.current_item.label}"
                                 f"  (<- -> pick, thumb up = go)")
                vis = draw_overlay(frame, hand.image_landmarks if hand else None, lines)
                if server:
                    server.push(vis)
                if args.show:
                    import cv2
                    cv2.imshow("PiDog Gesture", vis)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
    except KeyboardInterrupt:
        print("\n[INFO] Stopping ...")
    finally:
        robot.close()
        tracker.close()
        cam.close()
        if server:
            server.close()
        if log_file:
            log_file.close()
        if args.show:
            import cv2
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
