"""
test_stats_pipeline.py
======================

Smoke-test for the full stats-tracking pipeline.

Usage
-----
    python test_stats_pipeline.py --video path/to/video.mp4

Optional overrides
------------------
    --detector-weights   models/detector/rfdetr-m-basketball.pth
    --court-weights      models/court_keypoint/best.pt
    --template           assets/dst_homo.json
    --court-width        28.0
    --court-length       15.0
    --fps                30
    --confidence         0.4
    --max-frames         300
    --output-csv         outputs/stats/stats_summary.csv
    --output-video       outputs/pipeline_preview.mp4
    --no-display
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.homography.homography_step import HomographyStep
from src.detectors.players.rfdetr_detector import RFDETRDetector
from src.detectors.court.yolo_court_detector import YOLOCourtDetector
from src.stats.player_heatmap_stats import PlayerHeatmapTracker
from src.stats.stats_step import StatsStep
from src.core.frame_data import FrameData


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pipeline stats smoke-test"
    )

    p.add_argument(
        "--video",
        required=True,
        help="Path to input video",
    )

    p.add_argument(
        "--detector-weights",
        default="models/rfdetr-m-basketball.pth",
    )

    p.add_argument(
        "--court-weights",
        default="models/court_keypoint/yolo26m-court-v8a.pt",
    )

    p.add_argument(
        "--template",
        default="assets/dst_homo.json",
    )

    p.add_argument(
        "--court-width",
        type=float,
        default=28.0,
        help="Court width (m)",
    )

    p.add_argument(
        "--court-length",
        type=float,
        default=15.0,
        help="Court length (m)",
    )

    p.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="Override FPS (0 = read from video)",
    )

    p.add_argument(
        "--confidence",
        type=float,
        default=0.4,
    )

    p.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = full video)",
    )

    p.add_argument(
        "--output-csv",
        default="outputs/stats/stats_summary.csv",
    )

    p.add_argument(
        "--output-video",
        default="outputs/pipeline_preview.mp4",
        help="Path to annotated output video",
    )

    p.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window",
    )

    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check_file(path: str, label: str):
    if not Path(path).exists():
        print(f"[ERROR] {label} not found: {path}")
        sys.exit(1)


def draw_overlay(
    frame: np.ndarray,
    detections: list,
    homography_ok: bool,
    frame_id: int,
    fps_proc: float,
) -> np.ndarray:
    """
    Draw bounding boxes, track IDs and pipeline status.
    """

    vis = frame.copy()

    color_ok = (0, 200, 0)
    color_bad = (0, 0, 220)

    # ------------------------------------------------------------
    # Player detections / tracks
    # ------------------------------------------------------------

    for det in detections:
        if len(det) < 7:
            continue

        x1, y1, x2, y2, conf, _, tid = det[:7]

        tid = int(tid)

        cv2.rectangle(
            vis,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color_ok,
            2,
        )

        text_y = max(int(y1) - 6, 18)

        cv2.putText(
            vis,
            f"#{tid} {conf:.2f}",
            (int(x1), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color_ok,
            1,
            cv2.LINE_AA,
        )

    # ------------------------------------------------------------
    # Status
    # ------------------------------------------------------------

    hom_label = "H: OK" if homography_ok else "H: NONE"
    hom_color = color_ok if homography_ok else color_bad

    status = (
        f"Frame {frame_id} | "
        f"{hom_label} | "
        f"{fps_proc:.1f} fps | "
        f"detections: {len(detections)}"
    )

    cv2.putText(
        vis,
        status,
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        hom_color,
        2,
        cv2.LINE_AA,
    )

    return vis


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # -----------------------------------------------------------------------
    # Validate inputs
    # -----------------------------------------------------------------------

    check_file(args.video, "Video")
    check_file(args.detector_weights, "Detector weights")
    check_file(args.court_weights, "Court-keypoint weights")
    check_file(
        args.template,
        "Homography template (dst_homo.json)",
    )

    print("[*] Importing pipeline modules …")

    # -----------------------------------------------------------------------
    # Open input video
    # -----------------------------------------------------------------------

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {args.video}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = (
        args.fps
        if args.fps > 0
        else video_fps
    )

    max_frames = (
        args.max_frames
        if args.max_frames > 0
        else total_frames
    )

    print(f"[*] Video  : {args.video}")

    print(
        f"[*] FPS    : {fps:.2f}"
        f"  |  Resolution: {width}x{height}"
        f"  |  Total frames: {total_frames}"
        f"  |  Will process: {max_frames}"
    )

    # -----------------------------------------------------------------------
    # Output video
    # -----------------------------------------------------------------------

    output_video_path = Path(args.output_video)

    output_video_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_video_path),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        print(
            f"[ERROR] Cannot create output video: "
            f"{output_video_path}"
        )

        cap.release()
        sys.exit(1)

    print(
        f"[*] Annotated video will be saved to: "
        f"{output_video_path}"
    )

    # -----------------------------------------------------------------------
    # Build pipeline
    # -----------------------------------------------------------------------

    print("[*] Loading detector …")

    detector = RFDETRDetector(
        weights_path=args.detector_weights,
        confidence=args.confidence,
        frame_rate=int(fps),
    )

    print("[*] Loading court-keypoint detector …")

    court_detector = YOLOCourtDetector(
        weights_path=args.court_weights
    )

    print("[*] Building HomographyStep …")

    homo_step = HomographyStep(
        template_path=args.template
    )

    print("[*] Building PlayerHeatmapTracker …")

    tracker = PlayerHeatmapTracker(
        fps=fps
    )

    tracker.set_court_dimensions_from_template(
        homo_step._template
    )

    stats_step = StatsStep(
        tracker=tracker
    )

    # -----------------------------------------------------------------------
    # Counters
    # -----------------------------------------------------------------------

    frame_id = 0

    n_homo_ok = 0
    n_homo_none = 0

    n_detections_total = 0

    t_start = time.perf_counter()

    print(
        "\n[*] Starting processing loop …"
        "\n"
    )

    # -----------------------------------------------------------------------
    # Processing loop
    # -----------------------------------------------------------------------

    try:
        while frame_id < max_frames:

            ret, frame = cap.read()

            if not ret:
                print("[*] End of video reached.")
                break

            t_frame = time.perf_counter()

            # ---------------------------------------------------------------
            # 1. Detect + track players
            # ---------------------------------------------------------------

            detections = detector.track(frame)

            n_detections_total += len(detections)

            # ---------------------------------------------------------------
            # 2. Detect court keypoints
            # ---------------------------------------------------------------

            keypoints = court_detector.extract_keypoints(
                frame
            )

            # ---------------------------------------------------------------
            # 3. FrameData
            # ---------------------------------------------------------------

            fd = FrameData(
                frame_id=frame_id,
                image=frame,
                detections=detections,
                tracks=detections,
                court_keypoints=keypoints,
            )

            # ---------------------------------------------------------------
            # 4. Homography + statistics
            # ---------------------------------------------------------------

            fd = homo_step.process(fd)
            fd = stats_step.process(fd)

            H = fd.homography_matrix

            homography_ok = H is not None

            if homography_ok:
                n_homo_ok += 1
            else:
                n_homo_none += 1

            # ---------------------------------------------------------------
            # Diagnostics
            # ---------------------------------------------------------------

            if frame_id % 30 == 0:

                src_pts, dst_pts = (
                    homo_step._build_point_pairs(
                        keypoints
                    )
                )

                print(
                    f"  [DIAG] "
                    f"keypoints={len(keypoints):<3d}"
                    f"  matched_pairs={len(src_pts):<3d}"
                    f"  need>={homo_step.min_keypoints}"
                    f"  H="
                    f"{'OK' if H is not None else 'NONE'}"
                    + (
                        f"  det(H)="
                        f"{np.linalg.det(H):.4f}"
                        if H is not None
                        else ""
                    )
                )

            # ---------------------------------------------------------------
            # Processing FPS
            # ---------------------------------------------------------------

            elapsed_frame = (
                time.perf_counter() - t_frame
            )

            fps_proc = (
                1.0 / elapsed_frame
                if elapsed_frame > 0
                else 0.0
            )

            # ---------------------------------------------------------------
            # Create annotated frame
            # ---------------------------------------------------------------

            vis = draw_overlay(
                frame,
                detections,
                homography_ok,
                frame_id,
                fps_proc,
            )

            # ---------------------------------------------------------------
            # ALWAYS save annotated frame
            # ---------------------------------------------------------------

            writer.write(vis)

            # ---------------------------------------------------------------
            # Console report
            # ---------------------------------------------------------------

            if frame_id % 30 == 0:

                elapsed = (
                    time.perf_counter()
                    - t_start
                )

                fps_avg = (
                    frame_id / elapsed
                    if elapsed > 0
                    else 0.0
                )

                df_snap = (
                    tracker.get_stats_dataframe()
                )

                n_tracked = len(df_snap)

                print(
                    f"  frame "
                    f"{frame_id:>5d} / "
                    f"{max_frames}"
                    f"  |  detections="
                    f"{len(detections)}"
                    f"  |  tracked players="
                    f"{n_tracked}"
                    f"  |  proc "
                    f"{fps_avg:.1f} fps"
                )

            # ---------------------------------------------------------------
            # Optional live preview
            # ---------------------------------------------------------------

            if not args.no_display:

                cv2.imshow(
                    "Pipeline test - press Q to quit",
                    vis,
                )

                if (
                    cv2.waitKey(1) & 0xFF
                    == ord("q")
                ):
                    print("[*] User quit.")
                    frame_id += 1
                    break

            frame_id += 1

    finally:

        cap.release()

        writer.release()

        if not args.no_display:
            cv2.destroyAllWindows()

    # -----------------------------------------------------------------------
    # Final report
    # -----------------------------------------------------------------------

    elapsed_total = (
        time.perf_counter() - t_start
    )

    avg_fps = (
        frame_id / elapsed_total
        if elapsed_total > 0
        else 0.0
    )

    print("\n" + "=" * 60)

    print("  PIPELINE TEST REPORT")

    print("=" * 60)

    print(
        f"  Frames processed      : "
        f"{frame_id}"
    )

    print(
        f"  Total time            : "
        f"{elapsed_total:.2f}s"
        f"  ({avg_fps:.1f} fps avg)"
    )

    print(
        f"  Homography OK         : "
        f"{n_homo_ok}"
        f"  "
        f"({100 * n_homo_ok / max(frame_id, 1):.1f}%)"
    )

    print(
        f"  Homography NONE       : "
        f"{n_homo_none}"
        f"  "
        f"({100 * n_homo_none / max(frame_id, 1):.1f}%)"
    )

    print(
        f"  Total detections      : "
        f"{n_detections_total}"
    )

    print(
        f"  Annotated video       : "
        f"{output_video_path}"
    )

    # -----------------------------------------------------------------------
    # Statistics output
    # -----------------------------------------------------------------------

    csv_path = Path(args.output_csv)

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    stats_step.output_dir = str(
        csv_path.parent
    )

    stats_step.output_csv = str(
        csv_path
    )

    stats_step.output_heatmap = str(
        csv_path.with_name(
            "heatmap_whole.png"
        )
    )

    stats_step.finish()


if __name__ == "__main__":
    main()