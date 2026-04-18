from __future__ import annotations

import argparse
from pathlib import Path

from inference import YOLOInference
from qt_gui import run_qt_app
from video import process_video


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Video stream analysis with YOLO-based detection and risk estimation."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=project_root / "models" / "best.pt",
        help="Path to the trained YOLO model weights.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=project_root / "data" / "videos" / "test4.mp4",
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum confidence threshold for detections.",
    )
    parser.add_argument(
        "--mode",
        choices=("qt", "cli"),
        default="qt",
        help="Launch PySide6 GUI or run in OpenCV window mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "cli":
        inference_engine = YOLOInference(args.model, conf_threshold=args.conf)
        process_video(args.video, inference_engine)
        return

    run_qt_app(args.model, args.video, args.conf)


if __name__ == "__main__":
    main()
