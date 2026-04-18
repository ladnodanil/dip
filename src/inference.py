from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO

from risk import Detection


class YOLOInference:
    def __init__(self, model_path: str | Path, conf_threshold: float = 0.25) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.model = YOLO(str(self.model_path))

    @property
    def class_names(self) -> dict[int, str]:
        return self.model.names

    def predict(self, frame) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            verbose=False,
        )
        result = results[0]
        detections: list[Detection] = []

        if result.boxes is None:
            return detections

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
            detections.append(
                Detection(
                    class_name=self.class_names[class_id],
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections
