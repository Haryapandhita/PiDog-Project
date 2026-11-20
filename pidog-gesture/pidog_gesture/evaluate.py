"""
Gesture accuracy evaluation tool (for your report).

The program asks you to show each gesture several times. Each trial: a
3-second countdown (get ready), then predictions are recorded for a few
seconds. Output: per-gesture accuracy, a confusion matrix, average latency
and FPS, saved to CSV. The robot does NOT move.

Examples:
    python -m pidog_gesture.evaluate                      # on the robot, watch http://<ip>:8000
    python -m pidog_gesture.evaluate --camera webcam --show --trials 3
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import Counter, defaultdict
from datetime import datetime

from .gesture_classifier import Gesture, classify

TARGETS = [
    Gesture.OPEN_PALM, Gesture.FIST, Gesture.THUMB_UP, Gesture.THUMB_DOWN, Gesture.VICTORY,
    Gesture.ROCK, Gesture.POINT_UP, Gesture.POINT_DOWN, Gesture.POINT_LEFT, Gesture.POINT_RIGHT,
]


def main():
    p = argparse.ArgumentParser(description="Evaluate gesture accuracy")
    p.add_argument("--camera", default="pi")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--hflip", action="store_true")
    p.add_argument("--vflip", action="store_true")
    p.add_argument("--trials", type=int, default=5, help="trials per gesture")
    p.add_argument("--seconds", type=float, default=3.0, help="recording time per trial")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--show", action="store_true")
    p.add_argument("--out-dir", default="logs")
    args = p.parse_args()

    from .camera import open_camera
    from .hand_tracker import HandTracker
    from .preview import MJPEGServer, draw_overlay

    cam = open_camera(args.camera, args.width, args.height, args.hflip, args.vflip)
    tracker = HandTracker()
    server = MJPEGServer(args.port) if args.port else None
    if server:
        server.start()
        print(f"[INFO] Open http://<robot-ip>:{args.port} to see the instructions on the video")
    aspect = args.width / args.height

    os.makedirs(args.out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    frames_path = os.path.join(args.out_dir, f"eval_frames_{stamp}.csv")
    frames_file = open(frames_path, "w", newline="")
    fw = csv.writer(frames_file)
    fw.writerow(["target", "trial", "predicted", "latency_ms"])

    confusion = defaultdict(Counter)       # target -> Counter(predicted)
    latencies, frame_times = [], []

    def show(frame, hand, lines):
        if not (server or args.show):
            return
        vis = draw_overlay(frame, hand.image_landmarks if hand else None, lines)
        if server:
            server.push(vis)
        if args.show:
            import cv2
            cv2.imshow("Gesture Evaluation", vis)
            cv2.waitKey(1)

    try:
        for target in TARGETS:
            for trial in range(1, args.trials + 1):
                label = f"{target.value}  (trial {trial}/{args.trials})"
                print(f"\n>>> Get ready: {label}")
                t_end = time.monotonic() + 3.0
                while time.monotonic() < t_end:          # countdown
                    frame = cam.read()
                    hand = tracker.process(frame)
                    left = t_end - time.monotonic()
                    show(frame, hand, [f"GET READY: {label}", f"starting in {left:.1f} s"])

                print("    recording ...")
                t_end = time.monotonic() + args.seconds
                prev = time.monotonic()
                while time.monotonic() < t_end:          # record
                    frame = cam.read()
                    t0 = time.monotonic()
                    hand = tracker.process(frame)
                    pred = classify(hand.image_landmarks, hand.world_landmarks, aspect).gesture \
                        if hand else Gesture.NONE
                    lat = (time.monotonic() - t0) * 1000
                    now = time.monotonic()
                    frame_times.append(now - prev)
                    prev = now
                    latencies.append(lat)
                    confusion[target][pred] += 1
                    fw.writerow([target.value, trial, pred.value, f"{lat:.1f}"])
                    show(frame, hand, [f"RECORDING: {label}", f"predicted: {pred.value}"])
    except KeyboardInterrupt:
        print("\n[INFO] Stopped, computing partial results ...")
    finally:
        frames_file.close()
        tracker.close()
        cam.close()
        if server:
            server.close()

    # -------------------------------------------------------------- results
    summary_path = os.path.join(args.out_dir, f"eval_summary_{stamp}.csv")
    labels = [g.value for g in TARGETS] + [Gesture.UNKNOWN.value, Gesture.NONE.value]
    total_ok = total_n = 0
    print("\n================ EVALUATION RESULTS ================")
    print(f"{'gesture':<14}{'frames':>7}{'correct':>9}{'accuracy':>10}")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "frames", "correct", "accuracy"] + [f"pred_{l}" for l in labels])
        for target in TARGETS:
            row = confusion[target]
            n = sum(row.values())
            ok = row[target]
            total_ok += ok
            total_n += n
            acc = ok / n if n else 0.0
            print(f"{target.value:<14}{n:>7}{ok:>9}{acc:>9.1%}")
            w.writerow([target.value, n, ok, f"{acc:.4f}"] + [row[Gesture(l)] for l in labels])
    if total_n:
        print(f"{'TOTAL':<14}{total_n:>7}{total_ok:>9}{total_ok / total_n:>9.1%}")
    if latencies:
        print(f"\nAverage detection latency : {sum(latencies) / len(latencies):.1f} ms")
    if frame_times:
        mean_dt = sum(frame_times) / len(frame_times)
        print(f"Average FPS               : {1 / mean_dt:.1f}" if mean_dt > 0 else "")
    print(f"\nSummary + confusion matrix : {summary_path}")
    print(f"Per-frame data             : {frames_path}")


if __name__ == "__main__":
    main()
