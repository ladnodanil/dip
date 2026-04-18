from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2

from inference import YOLOInference
from report import export_csv_report
from risk import (
    Detection,
    IncidentMatch,
    calculate_risk,
    detect_incidents,
    get_alert_level,
    smooth_risk,
)


@dataclass(slots=True)
class LoggedIncident:
    frame_index: int
    timestamp_sec: float
    title: str
    severity: str
    description: str


@dataclass(slots=True)
class FrameAnalysisRecord:
    frame_index: int
    timestamp_sec: float
    detections: list[Detection]
    raw_risk: int
    smoothed_risk: int
    alert_level: str
    incidents: list[IncidentMatch]


@dataclass(slots=True)
class AnalysisRunResult:
    raw_risk_history: list[int] = field(default_factory=list)
    smoothed_risk_history: list[int] = field(default_factory=list)
    frame_records: list[FrameAnalysisRecord] = field(default_factory=list)
    event_log: list[LoggedIncident] = field(default_factory=list)
    csv_path: Path | None = None


FrameCallback = Callable[[object, FrameAnalysisRecord], bool | None]
StopCallback = Callable[[], bool]


def analyze_video(
    video_path: str | Path,
    inference_engine: YOLOInference,
    on_frame: FrameCallback | None = None,
    should_stop: StopCallback | None = None,
    start_frame: int = 0,
    csv_output_path: str | Path | None = None,
) -> AnalysisRunResult:
    video_path = Path(video_path)
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    result = AnalysisRunResult()
    frame_index = 0
    active_incident_keys: set[str] = set()

    if start_frame > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_index = start_frame

    try:
        while True:
            if should_stop and should_stop():
                break

            success, frame = capture.read()
            if not success:
                break

            frame_index += 1
            timestamp_sec = frame_index / fps
            detections = inference_engine.predict(frame)
            raw_risk = calculate_risk(detections)
            result.raw_risk_history.append(raw_risk)
            smoothed = smooth_risk(result.raw_risk_history)
            result.smoothed_risk_history.append(smoothed)
            alert_level = get_alert_level(smoothed)
            incidents = detect_incidents(detections)

            record = FrameAnalysisRecord(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                detections=detections,
                raw_risk=raw_risk,
                smoothed_risk=smoothed,
                alert_level=alert_level,
                incidents=incidents,
            )
            result.frame_records.append(record)

            current_keys = {incident.key for incident in incidents}
            new_keys = current_keys - active_incident_keys
            for incident in incidents:
                if incident.key in new_keys:
                    result.event_log.append(
                        LoggedIncident(
                            frame_index=frame_index,
                            timestamp_sec=timestamp_sec,
                            title=incident.title,
                            severity=incident.severity,
                            description=incident.description,
                        )
                    )
            active_incident_keys = current_keys

            annotated_frame = draw_detections(frame, detections, smoothed, alert_level)

            if on_frame is not None:
                keep_running = on_frame(annotated_frame, record)
                if keep_running is False:
                    break
    finally:
        capture.release()

    if csv_output_path is not None:
        result.csv_path = export_csv_report(result, csv_output_path)

    return result


def process_video(
    video_path: str | Path,
    inference_engine: YOLOInference,
    window_name: str = "Video Risk Analysis",
) -> AnalysisRunResult:
    def show_frame(frame, record: FrameAnalysisRecord) -> bool:
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        return key not in (27, ord("q"))

    try:
        return analyze_video(video_path, inference_engine, on_frame=show_frame)
    finally:
        cv2.destroyAllWindows()


def draw_detections(frame, detections: list[Detection], risk_value: int, alert_level: str):
    annotated_frame = frame.copy()

    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        color = get_box_color(detection.class_name)
        label = f"{detection.class_name}: {detection.confidence:.2f}"

        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated_frame,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    draw_risk_overlay(annotated_frame, risk_value, alert_level)
    return annotated_frame


def draw_risk_overlay(frame, risk_value: int, alert_level: str) -> None:
    color = get_risk_color(risk_value)
    cv2.rectangle(frame, (15, 15), (330, 90), (255, 255, 255), -1)
    cv2.putText(
        frame,
        f"Risk: {risk_value}",
        (25, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Level: {alert_level}",
        (25, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
        cv2.LINE_AA,
    )


def get_box_color(class_name: str) -> tuple[int, int, int]:
    danger_classes = {"fire", "smoke", "person-fall", "no-helmet", "no-vest"}
    safe_classes = {"helmet", "vest"}

    if class_name in danger_classes:
        return (0, 0, 255)
    if class_name in safe_classes:
        return (0, 180, 0)
    return (255, 180, 0)


def get_risk_color(risk_value: int) -> tuple[int, int, int]:
    if risk_value >= 70:
        return (0, 0, 255)
    if risk_value >= 40:
        return (0, 165, 255)
    return (0, 150, 0)
