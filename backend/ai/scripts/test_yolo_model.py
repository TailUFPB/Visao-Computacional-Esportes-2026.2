import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-video", required=True)

    parser.add_argument(
        "--max-frames",
        type=int,
        default=900,
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not Path(args.video).exists():
        raise FileNotFoundError(args.video)

    if not Path(args.weights).exists():
        raise FileNotFoundError(args.weights)

    Path(args.output_video).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"[*] Loading model: {args.weights}")

    model = YOLO(args.weights)

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {args.video}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        args.output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_id = 0
    total_detections = 0

    start = time.perf_counter()

    while frame_id < args.max_frames:
        ret, frame = cap.read()

        if not ret:
            break

        result = model.predict(
            frame,
            conf=args.confidence,
            verbose=False,
        )[0]

        annotated = result.plot()

        detections = (
            len(result.boxes)
            if result.boxes is not None
            else 0
        )

        total_detections += detections

        cv2.putText(
            annotated,
            f"Frame {frame_id} | objects: {detections}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        writer.write(annotated)

        if frame_id % 30 == 0:
            elapsed = time.perf_counter() - start

            proc_fps = (
                frame_id / elapsed
                if elapsed > 0
                else 0.0
            )

            print(
                f"frame {frame_id}/{args.max_frames}"
                f" | objects={detections}"
                f" | proc={proc_fps:.2f} fps"
            )

        frame_id += 1

    elapsed = time.perf_counter() - start

    cap.release()
    writer.release()

    print("\n" + "=" * 50)
    print("MODEL TEST REPORT")
    print("=" * 50)

    print(f"Frames processed : {frame_id}")
    print(f"Total objects    : {total_detections}")

    if elapsed > 0:
        print(
            f"Processing FPS   : "
            f"{frame_id / elapsed:.2f}"
        )

    print(f"Output           : {args.output_video}")


if __name__ == "__main__":
    main()