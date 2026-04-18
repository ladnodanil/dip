from __future__ import annotations

import sys
from pathlib import Path

import cv2
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from inference import YOLOInference
from video import AnalysisRunResult, FrameAnalysisRecord, LoggedIncident, analyze_video

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


class AnalysisWorker(QObject):
    frame_ready = Signal(object, object)
    status_changed = Signal(str)
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, model_path: Path, video_path: Path, conf_threshold: float, start_frame: int) -> None:
        super().__init__()
        self.model_path = model_path
        self.video_path = video_path
        self.conf_threshold = conf_threshold
        self.start_frame = start_frame
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            engine = YOLOInference(self.model_path, conf_threshold=self.conf_threshold)
            reports_dir = self.video_path.parent / "reports"
            csv_path = reports_dir / f"{self.video_path.stem}_report.csv"

            def on_frame(frame, record: FrameAnalysisRecord) -> bool:
                self.frame_ready.emit(frame, record)
                self.status_changed.emit(f"Обработка кадра {record.frame_index}")
                return not self._stop

            result = analyze_video(
                self.video_path,
                engine,
                on_frame=on_frame,
                should_stop=lambda: self._stop,
                start_frame=self.start_frame,
                csv_output_path=csv_path,
            )
            self.finished.emit(result)
        except Exception as error:  # pragma: no cover
            self.error.emit(str(error))


class RiskMeter(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._value = 0
        self._color = QColor("#2563eb")
        self.setMinimumHeight(16)

    def set_value(self, value: int, color: str) -> None:
        self._value = max(0, min(100, value))
        self._color = QColor(color)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(0, 3, 0, -3)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#dbe4ee"))
        painter.drawRoundedRect(rect, 6, 6)

        fill_width = int(rect.width() * self._value / 100)
        if fill_width > 0:
            fill_rect = rect.adjusted(0, 0, -(rect.width() - fill_width), 0)
            painter.setBrush(self._color)
            painter.drawRoundedRect(fill_rect, 6, 6)


class VideoLabel(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setStyleSheet(
            """
            QLabel {
                background: #020817;
                border: 1px solid #1e293b;
                border-radius: 18px;
                color: #cbd5e1;
                font-size: 18px;
                font-weight: 600;
            }
            """
        )
        self.setText("Предпросмотр видео")


class RiskAnalysisWindow(QMainWindow):
    def __init__(self, model_path: Path, default_video: Path, conf_threshold: float) -> None:
        super().__init__()
        self.model_path = model_path
        self.default_video = default_video
        self.conf_threshold = conf_threshold

        self.video_path = default_video
        self.total_frames = 0
        self.analysis_result = AnalysisRunResult()
        self.worker_thread: QThread | None = None
        self.worker: AnalysisWorker | None = None
        self.slider_dragging = False
        self.displayed_events: set[tuple[int, str]] = set()

        self.setWindowTitle("Система анализа видеопотока")
        self.resize(1420, 900)
        self.setMinimumSize(1200, 780)
        self.setStyleSheet(self._build_stylesheet())

        self._build_ui()
        self._load_video_preview(self.video_path)
        self._update_controls()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(22, 22, 22, 22)
        root.setSpacing(18)

        hero = QFrame()
        hero.setObjectName("heroCard")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 22, 24, 22)

        hero_text = QVBoxLayout()
        title = QLabel("Система анализа видеопотока")
        title.setObjectName("heroTitle")
        subtitle = QLabel("YOLO-детекция, сглаженный риск, журнал инцидентов и экспорт отчёта")
        subtitle.setObjectName("heroSubtitle")
        hero_text.addWidget(title)
        hero_text.addWidget(subtitle)
        hero_text.addStretch()

        project_badge = QFrame()
        project_badge.setObjectName("badgeCard")
        badge_layout = QVBoxLayout(project_badge)
        badge_layout.setContentsMargins(16, 14, 16, 14)
        badge_title = QLabel("Дипломный проект")
        badge_title.setObjectName("badgeTitle")
        badge_text = QLabel("Видеоаналитика производственной безопасности")
        badge_text.setObjectName("badgeText")
        badge_layout.addWidget(badge_title, alignment=Qt.AlignRight)
        badge_layout.addWidget(badge_text, alignment=Qt.AlignRight)

        hero_layout.addLayout(hero_text, 1)
        hero_layout.addWidget(project_badge)
        root.addWidget(hero)

        controls = QFrame()
        controls.setObjectName("card")
        controls_layout = QGridLayout(controls)
        controls_layout.setContentsMargins(18, 18, 18, 18)
        controls_layout.setHorizontalSpacing(12)
        controls_layout.setVerticalSpacing(12)

        self.select_button = QPushButton("Выбрать видео")
        self.select_button.clicked.connect(self._choose_video)

        self.video_path_label = QLabel(str(self.video_path))
        self.video_path_label.setObjectName("pathLabel")
        self.video_path_label.setWordWrap(True)

        self.start_button = QPushButton("Запустить анализ")
        self.start_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self._start_analysis)

        self.stop_button = QPushButton("Остановить")
        self.stop_button.clicked.connect(self._stop_analysis)

        self.graph_button = QPushButton("Показать график")
        self.graph_button.clicked.connect(self._show_graph)

        self.status_label = QLabel("Готово к запуску анализа.")
        self.status_label.setObjectName("mutedLabel")
        self.csv_label = QLabel("CSV-отчёт будет создан после анализа.")
        self.csv_label.setObjectName("mutedLabel")
        self.csv_label.setWordWrap(True)

        controls_layout.addWidget(self.select_button, 0, 0)
        controls_layout.addWidget(self.video_path_label, 0, 1)
        controls_layout.addWidget(self.start_button, 0, 2)
        controls_layout.addWidget(self.graph_button, 1, 0)
        controls_layout.addWidget(self.status_label, 1, 1)
        controls_layout.addWidget(self.stop_button, 1, 2)
        controls_layout.addWidget(self.csv_label, 2, 0, 1, 3)
        controls_layout.setColumnStretch(1, 1)
        root.addWidget(controls)

        content = QHBoxLayout()
        content.setSpacing(18)
        root.addLayout(content, 1)

        left_card = QFrame()
        left_card.setObjectName("card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(18, 18, 18, 18)
        left_layout.setSpacing(14)

        video_title = QLabel("Видео")
        video_title.setObjectName("sectionTitle")
        left_layout.addWidget(video_title)

        self.video_label = VideoLabel()
        left_layout.addWidget(self.video_label, 1)

        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setRange(0, 0)
        self.timeline.sliderPressed.connect(self._on_slider_press)
        self.timeline.sliderReleased.connect(self._on_slider_release)
        self.timeline.valueChanged.connect(self._on_slider_changed)
        left_layout.addWidget(self.timeline)

        self.frame_info_label = QLabel("Кадр: 0 / 0")
        self.frame_info_label.setObjectName("mutedLabel")
        left_layout.addWidget(self.frame_info_label)

        content.addWidget(left_card, 5)

        right_column = QVBoxLayout()
        right_column.setSpacing(18)
        content.addLayout(right_column, 3)

        status_card = QFrame()
        status_card.setObjectName("card")
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(18, 18, 18, 18)
        status_layout.setSpacing(14)

        status_title = QLabel("Текущее состояние")
        status_title.setObjectName("sectionTitle")
        status_layout.addWidget(status_title)

        risk_card = QFrame()
        risk_card.setObjectName("riskCard")
        risk_layout = QVBoxLayout(risk_card)
        risk_layout.setContentsMargins(18, 18, 18, 18)
        risk_layout.setSpacing(10)

        top_row = QHBoxLayout()
        self.risk_value_label = QLabel("Риск: 0")
        self.risk_value_label.setObjectName("riskValue")
        self.risk_badge = QLabel("НИЗКИЙ")
        self.risk_badge.setObjectName("riskBadge")
        top_row.addWidget(self.risk_value_label)
        top_row.addStretch()
        top_row.addWidget(self.risk_badge)
        risk_layout.addLayout(top_row)

        self.raw_risk_label = QLabel("Мгновенный риск: 0")
        self.raw_risk_label.setObjectName("mutedLabel")
        risk_layout.addWidget(self.raw_risk_label)

        self.risk_meter = RiskMeter()
        risk_layout.addWidget(self.risk_meter)
        status_layout.addWidget(risk_card)

        interp_title = QLabel("Интерпретация риска")
        interp_title.setObjectName("sectionSubTitle")
        interp_text = QLabel("0-39: Низкий\n40-69: Средний\n70-100: Высокий")
        interp_text.setObjectName("bodyLabel")
        status_layout.addWidget(interp_title)
        status_layout.addWidget(interp_text)

        right_column.addWidget(status_card)

        events_card = QFrame()
        events_card.setObjectName("card")
        events_layout = QVBoxLayout(events_card)
        events_layout.setContentsMargins(18, 18, 18, 18)
        events_layout.setSpacing(12)

        events_title = QLabel("Журнал инцидентов")
        events_title.setObjectName("sectionTitle")
        events_layout.addWidget(events_title)

        self.events_list = QListWidget()
        self.events_list.setObjectName("eventsList")
        events_layout.addWidget(self.events_list)
        right_column.addWidget(events_card, 1)

        self._update_risk_ui(0, 0, "Низкий")

    def _build_stylesheet(self) -> str:
        return """
        QMainWindow {
            background: #0b1220;
        }
        QFrame#heroCard {
            background: #0b1220;
            border: none;
        }
        QLabel#heroTitle {
            color: #f8fafc;
            font-size: 28px;
            font-weight: 700;
        }
        QLabel#heroSubtitle {
            color: #94a3b8;
            font-size: 12px;
        }
        QFrame#badgeCard {
            background: #111c34;
            border: 1px solid #1e3a8a;
            border-radius: 16px;
        }
        QLabel#badgeTitle {
            color: #93c5fd;
            font-size: 11px;
            font-weight: 700;
        }
        QLabel#badgeText {
            color: #e2e8f0;
            font-size: 10px;
        }
        QFrame#card {
            background: #f8fbff;
            border: 1px solid #d6e0ea;
            border-radius: 22px;
        }
        QFrame#riskCard {
            background: #e8f1fb;
            border-radius: 18px;
            border: 1px solid #d6e0ea;
        }
        QLabel#sectionTitle {
            color: #0f172a;
            font-size: 16px;
            font-weight: 700;
        }
        QLabel#sectionSubTitle {
            color: #0f172a;
            font-size: 13px;
            font-weight: 700;
        }
        QLabel#pathLabel {
            color: #334155;
            background: white;
            border: 1px solid #d6e0ea;
            border-radius: 14px;
            padding: 10px 12px;
        }
        QLabel#mutedLabel {
            color: #64748b;
            font-size: 11px;
        }
        QLabel#bodyLabel {
            color: #0f172a;
            font-size: 12px;
        }
        QLabel#riskValue {
            color: #0f172a;
            font-size: 28px;
            font-weight: 700;
        }
        QLabel#riskBadge {
            background: #dbeafe;
            color: #1d4ed8;
            border-radius: 12px;
            padding: 6px 10px;
            font-size: 11px;
            font-weight: 700;
        }
        QPushButton {
            background: white;
            color: #0f172a;
            border: 1px solid #d6e0ea;
            border-radius: 14px;
            padding: 10px 16px;
            font-size: 12px;
            font-weight: 600;
        }
        QPushButton:hover {
            background: #eff6ff;
            border-color: #93c5fd;
        }
        QPushButton#primaryButton {
            background: #2563eb;
            color: white;
            border: none;
        }
        QPushButton#primaryButton:hover {
            background: #1d4ed8;
        }
        QListWidget#eventsList {
            background: white;
            border: 1px solid #d6e0ea;
            border-radius: 14px;
            padding: 8px;
        }
        QListWidget#eventsList::item {
            padding: 8px 6px;
            border-bottom: 1px solid #edf2f7;
        }
        QSlider::groove:horizontal {
            height: 10px;
            background: #cfe0fb;
            border-radius: 5px;
        }
        QSlider::sub-page:horizontal {
            background: #2563eb;
            border-radius: 5px;
        }
        QSlider::handle:horizontal {
            background: white;
            border: 2px solid #2563eb;
            width: 18px;
            margin: -5px 0;
            border-radius: 9px;
        }
        """

    def _choose_video(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите видео",
            str(self.video_path.parent),
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        if not selected:
            return

        self.video_path = Path(selected)
        self.video_path_label.setText(str(self.video_path))
        self._load_video_preview(self.video_path)
        self.status_label.setText("Видео выбрано. Можно перематывать ползунок и запускать анализ.")
        self.csv_label.setText("CSV-отчёт будет создан после анализа.")

    def _start_analysis(self) -> None:
        if self.worker_thread is not None:
            return
        if not self.video_path.exists():
            QMessageBox.critical(self, "Ошибка видео", f"Файл не найден:\n{self.video_path}")
            return

        self.analysis_result = AnalysisRunResult()
        self.displayed_events.clear()
        self.events_list.clear()
        self._update_risk_ui(0, 0, "Низкий")
        self.status_label.setText("Анализ выполняется...")
        self.csv_label.setText("Формируется CSV-отчёт...")

        self.worker_thread = QThread()
        self.worker = AnalysisWorker(
            self.model_path,
            self.video_path,
            self.conf_threshold,
            self.timeline.value(),
        )
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.frame_ready.connect(self._handle_frame)
        self.worker.status_changed.connect(self.status_label.setText)
        self.worker.finished.connect(self._analysis_finished)
        self.worker.error.connect(self._analysis_error)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.error.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self._cleanup_worker)
        self.worker_thread.start()
        self._update_controls()

    def _stop_analysis(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.status_label.setText("Остановка анализа...")

    def _cleanup_worker(self) -> None:
        if self.worker is not None:
            self.worker.deleteLater()
        if self.worker_thread is not None:
            self.worker_thread.deleteLater()
        self.worker = None
        self.worker_thread = None
        self._update_controls()

    def _analysis_finished(self, result: AnalysisRunResult) -> None:
        self.analysis_result = result
        self.status_label.setText(f"Анализ завершён: {self.video_path.name}")
        if result.csv_path is not None:
            self.csv_label.setText(f"CSV-отчёт сохранён: {result.csv_path}")
        self._refresh_event_log(result.event_log)
        self._update_controls()

    def _analysis_error(self, message: str) -> None:
        self.status_label.setText("Ошибка во время анализа.")
        QMessageBox.critical(self, "Ошибка анализа", message)

    def _handle_frame(self, frame, record: FrameAnalysisRecord) -> None:
        self._display_frame(frame)
        self._update_risk_ui(record.smoothed_risk, record.raw_risk, record.alert_level)
        self.timeline.blockSignals(True)
        self.timeline.setValue(record.frame_index)
        self.timeline.blockSignals(False)
        self._update_frame_label(record.frame_index)
        self._append_live_events(record)

    def _append_live_events(self, record: FrameAnalysisRecord) -> None:
        for incident in record.incidents:
            event_key = (record.frame_index, incident.title)
            if event_key in self.displayed_events:
                continue

            self.displayed_events.add(event_key)
            item = QListWidgetItem(
                f"[{record.timestamp_sec:06.2f} c] {incident.title}\n{incident.description}"
            )
            if incident.severity == "critical":
                item.setForeground(QColor("#b91c1c"))
            elif incident.severity == "high":
                item.setForeground(QColor("#c2410c"))
            else:
                item.setForeground(QColor("#1d4ed8"))
            self.events_list.insertItem(0, item)

    def _refresh_event_log(self, event_log: list[LoggedIncident]) -> None:
        self.events_list.clear()
        for incident in event_log:
            item = QListWidgetItem(
                f"[{incident.timestamp_sec:06.2f} c] {incident.title}\n{incident.description}"
            )
            item.setData(Qt.UserRole, incident.severity)
            if incident.severity == "critical":
                item.setForeground(QColor("#b91c1c"))
            elif incident.severity == "high":
                item.setForeground(QColor("#c2410c"))
            else:
                item.setForeground(QColor("#1d4ed8"))
            self.events_list.addItem(item)

    def _show_graph(self) -> None:
        if not self.analysis_result.frame_records:
            QMessageBox.information(self, "График", "Данные риска пока отсутствуют.")
            return
        if plt is None:
            QMessageBox.warning(self, "График", "Пакет matplotlib не установлен.")
            return

        plt.figure(figsize=(10, 4))
        plt.plot(self.analysis_result.raw_risk_history, color="#94a3b8", linewidth=1.5, label="Мгновенный риск")
        plt.plot(self.analysis_result.smoothed_risk_history, color="#2563eb", linewidth=2.5, label="Сглаженный риск")
        plt.title("Изменение уровня риска по кадрам")
        plt.xlabel("Кадр")
        plt.ylabel("Риск")
        plt.ylim(0, 100)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    def _load_video_preview(self, video_path: Path) -> None:
        if not video_path.exists():
            self.video_label.setText("Предпросмотр видео")
            return

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            self.video_label.setText("Не удалось открыть видео")
            return

        try:
            self.total_frames = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
            success, frame = capture.read()
        finally:
            capture.release()

        if not success:
            self.video_label.setText("Видео не содержит кадров")
            return

        self.timeline.setRange(0, max(0, self.total_frames - 1))
        self.timeline.setValue(0)
        self._update_frame_label(0)
        self._display_frame(frame)

    def _show_selected_frame(self, frame_index: int) -> None:
        if not self.video_path.exists():
            return

        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            return

        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
        finally:
            capture.release()

        if success:
            self._display_frame(frame)
            self.status_label.setText(f"Выбран кадр {frame_index}. Анализ начнётся с этой позиции.")

    def _display_frame(self, frame) -> None:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb_frame.shape[:2]
        image = QImage(rgb_frame.data, width, height, width * 3, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        scaled = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.video_path.exists():
            QTimer.singleShot(0, lambda: self._show_selected_frame(self.timeline.value()))

    def _on_slider_press(self) -> None:
        self.slider_dragging = True

    def _on_slider_release(self) -> None:
        self.slider_dragging = False
        if self.worker_thread is None:
            self._show_selected_frame(self.timeline.value())

    def _on_slider_changed(self, value: int) -> None:
        self._update_frame_label(value)
        if self.slider_dragging and self.worker_thread is None:
            self._show_selected_frame(value)

    def _update_frame_label(self, frame_index: int) -> None:
        self.frame_info_label.setText(f"Кадр: {frame_index} / {self.total_frames}")

    def _update_controls(self) -> None:
        running = self.worker_thread is not None
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        self.graph_button.setEnabled(bool(self.analysis_result.frame_records))
        self.timeline.setEnabled(not running and self.total_frames > 1)

    def _update_risk_ui(self, smoothed_risk: int, raw_risk: int, alert_level: str) -> None:
        self.risk_value_label.setText(f"Риск: {smoothed_risk}")
        self.raw_risk_label.setText(f"Мгновенный риск: {raw_risk}")

        if alert_level == "Высокий":
            color = "#b91c1c"
            bg = "#fee2e2"
        elif alert_level == "Средний":
            color = "#c2410c"
            bg = "#ffedd5"
        else:
            color = "#15803d"
            bg = "#dcfce7"

        self.risk_badge.setText(alert_level.upper())
        self.risk_badge.setStyleSheet(
            f"background: {bg}; color: {color}; border-radius: 12px; padding: 6px 10px; font-size: 11px; font-weight: 700;"
        )
        self.risk_meter.set_value(smoothed_risk, color)


def run_qt_app(model_path: Path, video_path: Path, conf_threshold: float) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = RiskAnalysisWindow(model_path, video_path, conf_threshold)
    window.show()
    return app.exec()
