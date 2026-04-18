from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video import AnalysisRunResult


def export_csv_report(result: "AnalysisRunResult", output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "frame_index",
                "timestamp_sec",
                "raw_risk",
                "smoothed_risk",
                "alert_level",
                "detections",
                "incidents",
            ]
        )

        for record in result.frame_records:
            detections_text = "; ".join(
                f"{detection.class_name} ({detection.confidence:.2f})"
                for detection in record.detections
            )
            incidents_text = "; ".join(match.title for match in record.incidents)
            writer.writerow(
                [
                    record.frame_index,
                    f"{record.timestamp_sec:.2f}",
                    record.raw_risk,
                    record.smoothed_risk,
                    record.alert_level,
                    detections_text,
                    incidents_text,
                ]
            )

    return output_path
