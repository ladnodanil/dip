from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Iterable


RISK_WEIGHTS: dict[str, float] = {
    "fire": 100.0,
    "smoke": 70.0,
    "person-fall": 80.0,
    "no-helmet": 50.0,
    "no-vest": 40.0,
    "helmet": -20.0,
    "vest": -15.0,
}

SMOOTHING_WINDOW = 10


@dataclass(slots=True)
class Detection:
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass(slots=True)
class IncidentMatch:
    key: str
    title: str
    severity: str
    description: str


def calculate_risk(
    detections: Iterable[Detection],
    weights: dict[str, float] | None = None,
) -> int:
    active_weights = weights or RISK_WEIGHTS
    risk_score = 0.0

    for detection in detections:
        name = detection.class_name.lower()
        risk_score += detection.confidence * active_weights.get(name, 0.0)

    return clamp_risk(risk_score)


def smooth_risk(risk_history: list[int], window_size: int = SMOOTHING_WINDOW) -> int:
    if not risk_history:
        return 0

    window = risk_history[-window_size:]
    return clamp_risk(mean(window))


def get_alert_level(risk_value: int) -> str:
    if risk_value >= 70:
        return "Высокий"
    if risk_value >= 40:
        return "Средний"
    return "Низкий"


def detect_incidents(detections: Iterable[Detection]) -> list[IncidentMatch]:
    normalized_names = [detection.class_name.lower() for detection in detections]
    names = set(normalized_names)
    incidents: list[IncidentMatch] = []

    if "fire" in names:
        incidents.append(
            IncidentMatch(
                key="fire_detected",
                title="Обнаружен огонь",
                severity="critical",
                description="В кадре обнаружен источник огня. Требуется немедленная реакция.",
            )
        )

    if "person-fall" in names:
        incidents.append(
            IncidentMatch(
                key="person_fall",
                title="Зафиксировано падение человека",
                severity="high",
                description="Обнаружено возможное падение сотрудника или потеря устойчивости.",
            )
        )

    if "person" in names and "no-helmet" in names:
        incidents.append(
            IncidentMatch(
                key="person_no_helmet",
                title="Человек без каски",
                severity="high",
                description="Обнаружен сотрудник без защитной каски в рабочей зоне.",
            )
        )

    if "person" in names and "no-vest" in names:
        incidents.append(
            IncidentMatch(
                key="person_no_vest",
                title="Человек без жилета",
                severity="medium",
                description="Обнаружен сотрудник без сигнального жилета.",
            )
        )

    if "smoke" in names and "fire" not in names:
        incidents.append(
            IncidentMatch(
                key="smoke_detected",
                title="Обнаружен дым",
                severity="medium",
                description="В кадре обнаружен дым. Необходимо проверить возможный источник возгорания.",
            )
        )

    return incidents


def clamp_risk(value: float) -> int:
    return int(max(0, min(100, round(value))))
