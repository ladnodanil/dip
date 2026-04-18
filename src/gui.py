from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from inference import YOLOInference
from video import analyze_video

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


class RiskAnalysisApp:
    def __init__(self, root: tk.Tk, model_path: Path, default_video: Path, conf_threshold: float) -> None:
        self.root = root
        self.model_path = model_path
        self.default_video = default_video
        self.conf_threshold = conf_threshold

        self.video_path = tk.StringVar(value=str(default_video))
        self.status_text = tk.StringVar(value="Готово к запуску анализа.")
        self.risk_text = tk.StringVar(value="Риск: 0")
        self.frame_position = tk.DoubleVar(value=0)
        self.frame_info_text = tk.StringVar(value="Кадр: 0 / 0")

        self.inference_engine: YOLOInference | None = None
        self.worker_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.frame_queue: queue.Queue[tuple[str, object | int | str]] = queue.Queue()
        self.risk_history: list[int] = []
        self.current_image: ImageTk.PhotoImage | None = None
        self.total_frames = 0
        self.slider_dragging = False
        self.updating_slider = False

        self._configure_styles()
        self._build_layout()
        self._load_video_preview(Path(self.video_path.get()))
        self._update_controls()
        self._schedule_queue_poll()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_styles(self) -> None:
        self.colors = {
            "bg": "#0b1220",
            "panel": "#f7fafc",
            "panel_alt": "#e8f1fb",
            "accent": "#1d4ed8",
            "accent_dark": "#0f172a",
            "text": "#0f172a",
            "muted": "#475569",
            "line": "#d6e0ea",
            "success": "#15803d",
            "warning": "#c2410c",
            "danger": "#b91c1c",
            "video_bg": "#020817",
            "hero_subtle": "#93c5fd",
        }

        style = ttk.Style()
        style.theme_use("clam")

        self.root.configure(bg=self.colors["bg"])

        style.configure(".", background=self.colors["bg"], foreground=self.colors["text"], font=("Segoe UI", 10))
        style.configure("App.TFrame", background=self.colors["bg"])
        style.configure("Card.TFrame", background=self.colors["panel"])
        style.configure(
            "Card.TLabelframe",
            background=self.colors["panel"],
            bordercolor=self.colors["line"],
            relief="solid",
            borderwidth=1,
        )
        style.configure(
            "Card.TLabelframe.Label",
            background=self.colors["panel"],
            foreground=self.colors["accent_dark"],
            font=("Segoe UI", 10, "bold"),
        )
        style.configure("Title.TLabel", background=self.colors["bg"], foreground=self.colors["text"], font=("Segoe UI", 22, "bold"))
        style.configure("Subtitle.TLabel", background=self.colors["bg"], foreground=self.colors["muted"], font=("Segoe UI", 10))
        style.configure("Metric.TLabel", background=self.colors["panel"], foreground=self.colors["accent_dark"], font=("Segoe UI", 24, "bold"))
        style.configure("Body.TLabel", background=self.colors["panel"], foreground=self.colors["text"], font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=self.colors["panel"], foreground=self.colors["muted"], font=("Segoe UI", 10))
        style.configure(
            "Primary.TButton",
            background=self.colors["accent"],
            foreground="white",
            borderwidth=0,
            focusthickness=0,
            padding=(16, 11),
            font=("Segoe UI", 10, "bold"),
        )
        style.map("Primary.TButton", background=[("active", "#2563eb"), ("disabled", "#94a3b8")])
        style.configure(
            "Secondary.TButton",
            background="#ffffff",
            foreground=self.colors["accent_dark"],
            borderwidth=1,
            bordercolor=self.colors["line"],
            focusthickness=0,
            padding=(14, 11),
            font=("Segoe UI", 10, "bold"),
        )
        style.map("Secondary.TButton", background=[("active", "#eff6ff"), ("disabled", "#e2e8f0")])
        style.configure(
            "Plain.TEntry",
            fieldbackground="white",
            foreground=self.colors["text"],
            bordercolor=self.colors["line"],
            lightcolor=self.colors["line"],
            darkcolor=self.colors["line"],
            padding=8,
        )
        style.configure(
            "Accent.Horizontal.TScale",
            background=self.colors["panel"],
            troughcolor="#bfdbfe",
            sliderthickness=16,
        )

    def _build_layout(self) -> None:
        self.root.title("Система анализа видеопотока")
        self.root.geometry("1180x760")
        self.root.minsize(960, 680)

        container = ttk.Frame(self.root, padding=18, style="App.TFrame")
        container.pack(fill="both", expand=True)

        hero = tk.Frame(container, bg=self.colors["bg"], highlightthickness=0, bd=0, padx=0, pady=0)
        hero.pack(fill="x", pady=(0, 16))

        title_row = tk.Frame(hero, bg=self.colors["bg"])
        title_row.pack(fill="x")
        title_left = tk.Frame(title_row, bg=self.colors["bg"])
        title_left.pack(side="left", anchor="w")
        title_right = tk.Frame(
            title_row,
            bg="#111c34",
            padx=16,
            pady=12,
            highlightbackground="#1e3a8a",
            highlightthickness=1,
        )
        title_right.pack(side="right")

        tk.Label(
            title_left,
            text="Система анализа видеопотока",
            bg=self.colors["bg"],
            fg="#f8fafc",
            font=("Segoe UI", 24, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_left,
            text="YOLO-детекция, оценка риска и интерактивная работа с видеозаписью",
            bg=self.colors["bg"],
            fg="#94a3b8",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(6, 0))
        tk.Label(
            title_right,
            text="Дипломный проект",
            bg="#111c34",
            fg=self.colors["hero_subtle"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="e")
        tk.Label(
            title_right,
            text="Мониторинг опасных ситуаций",
            bg="#111c34",
            fg="#e2e8f0",
            font=("Segoe UI", 9),
        ).pack(anchor="e", pady=(4, 0))

        controls = ttk.LabelFrame(container, text="Управление", padding=14, style="Card.TLabelframe")
        controls.pack(fill="x")

        controls.columnconfigure(1, weight=1)

        ttk.Button(controls, text="Выбрать видео", command=self._choose_video, style="Secondary.TButton").grid(row=0, column=0, padx=(0, 10), pady=4)
        ttk.Entry(controls, textvariable=self.video_path, style="Plain.TEntry").grid(row=0, column=1, sticky="ew", pady=4)
        self.start_button = ttk.Button(controls, text="Запустить анализ", command=self._start_analysis, style="Primary.TButton")
        self.start_button.grid(row=0, column=2, padx=(10, 0), pady=4)

        self.stop_button = ttk.Button(controls, text="Остановить", command=self._stop_analysis, style="Secondary.TButton")
        self.stop_button.grid(row=1, column=2, padx=(10, 0), pady=4)

        self.chart_button = ttk.Button(controls, text="Показать график", command=self._show_graph, style="Secondary.TButton")
        self.chart_button.grid(row=1, column=0, padx=(0, 10), pady=4, sticky="w")

        ttk.Label(controls, textvariable=self.status_text, style="Muted.TLabel").grid(row=1, column=1, sticky="w", pady=4)

        content = ttk.Frame(container, style="App.TFrame")
        content.pack(fill="both", expand=True, pady=(16, 0))
        content.columnconfigure(0, weight=4)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        video_panel = ttk.LabelFrame(content, text="Видео", padding=12, style="Card.TLabelframe")
        video_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        video_panel.rowconfigure(0, weight=1)
        video_panel.columnconfigure(0, weight=1)
        video_panel.rowconfigure(1, weight=0)

        video_shell = tk.Frame(video_panel, bg=self.colors["video_bg"], padx=14, pady=14, highlightbackground="#1e293b", highlightthickness=1)
        video_shell.grid(row=0, column=0, sticky="nsew")
        video_shell.grid_rowconfigure(0, weight=1)
        video_shell.grid_columnconfigure(0, weight=1)

        self.video_label = tk.Label(
            video_shell,
            anchor="center",
            bg=self.colors["video_bg"],
            fg="#e2e8f0",
            relief="flat",
            bd=0,
        )
        self.video_label.grid(row=0, column=0, sticky="nsew")

        slider_frame = ttk.Frame(video_panel, style="Card.TFrame")
        slider_frame.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        slider_frame.columnconfigure(0, weight=1)

        self.timeline = ttk.Scale(
            slider_frame,
            from_=0,
            to=0,
            variable=self.frame_position,
            command=self._on_timeline_change,
            style="Accent.Horizontal.TScale",
        )
        self.timeline.grid(row=0, column=0, sticky="ew")
        self.timeline.bind("<ButtonPress-1>", self._on_slider_press)
        self.timeline.bind("<ButtonRelease-1>", self._on_slider_release)

        ttk.Label(slider_frame, textvariable=self.frame_info_text, style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))

        sidebar = ttk.LabelFrame(content, text="Текущее состояние", padding=14, style="Card.TLabelframe")
        sidebar.grid(row=0, column=1, sticky="nsew")

        risk_card = tk.Frame(sidebar, bg=self.colors["panel_alt"], padx=18, pady=18, highlightbackground=self.colors["line"], highlightthickness=1)
        risk_card.pack(fill="x", pady=(0, 14))
        risk_top = tk.Frame(risk_card, bg=self.colors["panel_alt"])
        risk_top.pack(fill="x")
        self.risk_badge = tk.Label(
            risk_top,
            text="НИЗКИЙ",
            bg="#dbeafe",
            fg="#1d4ed8",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self.risk_badge.pack(side="right")
        self.risk_value_label = tk.Label(
            risk_top,
            textvariable=self.risk_text,
            bg=self.colors["panel_alt"],
            fg=self.colors["accent_dark"],
            font=("Segoe UI", 24, "bold"),
        )
        self.risk_value_label.pack(anchor="w", side="left")
        tk.Label(
            risk_card,
            text="Текущий показатель на основе детекций YOLO",
            bg=self.colors["panel_alt"],
            fg=self.colors["muted"],
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(6, 0))
        self.risk_meter = tk.Canvas(risk_card, height=14, bg=self.colors["panel_alt"], highlightthickness=0)
        self.risk_meter.pack(fill="x", pady=(14, 0))

        tk.Label(
            sidebar,
            text="Интерпретация риска",
            bg=self.colors["panel"],
            fg=self.colors["text"],
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")
        ttk.Label(sidebar, text="0-39: Низкий\n40-69: Средний\n70-100: Высокий", style="Body.TLabel", justify="left").pack(
            anchor="w",
            pady=(6, 14),
        )
        ttk.Label(
            sidebar,
            text="Объекты с отрицательными весами уменьшают итоговый показатель риска.",
            style="Muted.TLabel",
            wraplength=220,
            justify="left",
        ).pack(anchor="w")

        legend = tk.Frame(sidebar, bg=self.colors["panel"], highlightbackground=self.colors["line"], highlightthickness=1, padx=12, pady=12)
        legend.pack(fill="x", pady=(16, 0))
        tk.Label(
            legend,
            text="Цветовая логика",
            bg=self.colors["panel"],
            fg=self.colors["text"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")
        tk.Label(
            legend,
            text="Красный: опасные объекты\nЗелёный: средства защиты\nОранжевый: нейтральные классы",
            bg=self.colors["panel"],
            fg=self.colors["muted"],
            font=("Segoe UI", 10),
            justify="left",
        ).pack(anchor="w", pady=(6, 0))

    def _choose_video(self) -> None:
        selected_path = filedialog.askopenfilename(
            title="Выберите видео",
            initialdir=str(self.default_video.parent),
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if selected_path:
            self.video_path.set(selected_path)
            self._load_video_preview(Path(selected_path))
            self.status_text.set("Видео выбрано. Можно запускать анализ или перематывать ползунок.")

    def _start_analysis(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return

        selected_video = Path(self.video_path.get())
        if not selected_video.exists():
            messagebox.showerror("Ошибка видео", f"Файл не найден:\n{selected_video}")
            return

        try:
            self.inference_engine = YOLOInference(self.model_path, conf_threshold=self.conf_threshold)
        except Exception as error:  # pragma: no cover
            messagebox.showerror("Ошибка модели", str(error))
            return

        self.stop_event.clear()
        self.risk_history = []
        self.risk_text.set("Риск: 0")
        self.status_text.set("Анализ выполняется...")

        self.worker_thread = threading.Thread(
            target=self._run_analysis,
            args=(selected_video, int(self.frame_position.get())),
            daemon=True,
        )
        self.worker_thread.start()
        self._update_controls()

    def _run_analysis(self, video_path: Path, start_frame: int) -> None:
        assert self.inference_engine is not None

        def on_frame(frame, risk_value: int, frame_index: int) -> bool:
            self.frame_queue.put(("frame", frame, risk_value))
            self.frame_queue.put(("progress", frame_index, 0))
            self.frame_queue.put(("status", f"Обработка кадра {frame_index}", 0))
            return not self.stop_event.is_set()

        try:
            history = analyze_video(
                video_path,
                self.inference_engine,
                on_frame=on_frame,
                should_stop=self.stop_event.is_set,
                start_frame=start_frame,
            )
            self.frame_queue.put(("finished", history, str(video_path)))
        except Exception as error:
            self.frame_queue.put(("error", str(error), 0))

    def _stop_analysis(self) -> None:
        self.stop_event.set()
        self.status_text.set("Остановка анализа...")
        self._update_controls()

    def _show_graph(self) -> None:
        if not self.risk_history:
            messagebox.showinfo("График", "Данные риска пока отсутствуют.")
            return
        if plt is None:
            messagebox.showwarning("График", "Пакет matplotlib не установлен.")
            return

        plt.figure(figsize=(10, 4))
        plt.plot(self.risk_history, color="#d9480f", linewidth=2)
        plt.title("Изменение уровня риска по кадрам")
        plt.xlabel("Кадр")
        plt.ylabel("Риск")
        plt.ylim(0, 100)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _schedule_queue_poll(self) -> None:
        self._process_queue()
        self.root.after(30, self._schedule_queue_poll)

    def _process_queue(self) -> None:
        while not self.frame_queue.empty():
            event, payload, extra = self.frame_queue.get()

            if event == "frame":
                self._display_frame(payload)
                self.risk_text.set(f"Риск: {extra}")
                self._update_risk_accent(int(extra))
            elif event == "status":
                self.status_text.set(str(payload))
            elif event == "progress":
                self._set_slider_position(int(payload))
            elif event == "finished":
                self.risk_history = list(payload)
                self.status_text.set(f"Анализ завершён: {extra}")
                self.stop_event.clear()
                self.worker_thread = None
                self._update_controls()
            elif event == "error":
                self.stop_event.clear()
                self.worker_thread = None
                self.status_text.set("Ошибка во время анализа.")
                self._update_controls()
                messagebox.showerror("Ошибка анализа", str(payload))

    def _display_frame(self, frame) -> None:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized_frame = self._resize_for_preview(rgb_frame, max_width=860, max_height=560)
        image = Image.fromarray(resized_frame)
        self.current_image = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=self.current_image)

    def _resize_for_preview(self, frame, max_width: int, max_height: int):
        height, width = frame.shape[:2]
        scale = min(max_width / width, max_height / height, 1.0)
        new_size = (int(width * scale), int(height * scale))
        return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    def _update_controls(self) -> None:
        is_running = self.worker_thread is not None and self.worker_thread.is_alive()
        self.start_button.configure(state="disabled" if is_running else "normal")
        self.stop_button.configure(state="normal" if is_running else "disabled")
        self.chart_button.configure(state="normal" if self.risk_history else "disabled")
        self.timeline.configure(state="disabled" if is_running or self.total_frames <= 1 else "normal")

    def _on_close(self) -> None:
        self.stop_event.set()
        self.root.destroy()

    def _load_video_preview(self, video_path: Path) -> None:
        if not video_path.exists():
            self._show_placeholder()
            return

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            self._show_placeholder("Не удалось открыть видео")
            return

        try:
            self.total_frames = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
            success, frame = capture.read()
        finally:
            capture.release()

        if not success:
            self._show_placeholder("Видео не содержит кадров")
            return

        self.timeline.configure(to=max(0, self.total_frames - 1))
        self._set_slider_position(0)
        self._update_frame_info(0)
        self._display_frame(frame)

    def _show_placeholder(self, title: str = "Предпросмотр видео") -> None:
        placeholder = 255 * (1 - cv2.getGaussianKernel(540, 120) @ cv2.getGaussianKernel(960, 180).T / 255.0)
        placeholder = placeholder.clip(220, 255).astype("uint8")
        placeholder = cv2.cvtColor(placeholder, cv2.COLOR_GRAY2BGR)
        cv2.putText(
            placeholder,
            title,
            (240, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (60, 60, 60),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            placeholder,
            "Выберите файл и используйте ползунок для перемотки",
            (120, 310),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (90, 90, 90),
            2,
            cv2.LINE_AA,
        )
        self.total_frames = 0
        self.timeline.configure(to=0)
        self._set_slider_position(0)
        self._update_frame_info(0)
        self._display_frame(placeholder)
        self._update_risk_accent(0)

    def _on_timeline_change(self, value: str) -> None:
        frame_index = int(float(value))
        self._update_frame_info(frame_index)

        if self.updating_slider or not self.slider_dragging:
            return

        if self.worker_thread and self.worker_thread.is_alive():
            return

        self._show_selected_frame(frame_index)

    def _on_slider_press(self, _event) -> None:
        self.slider_dragging = True

    def _on_slider_release(self, _event) -> None:
        self.slider_dragging = False
        self._show_selected_frame(int(self.frame_position.get()))

    def _show_selected_frame(self, frame_index: int) -> None:
        video_path = Path(self.video_path.get())
        if not video_path.exists():
            return

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return

        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
        finally:
            capture.release()

        if success:
            self._display_frame(frame)
            self.status_text.set(f"Выбран кадр {frame_index}. Анализ начнётся с этой позиции.")

    def _set_slider_position(self, frame_index: int) -> None:
        self.updating_slider = True
        self.frame_position.set(frame_index)
        self.updating_slider = False
        self._update_frame_info(frame_index)

    def _update_frame_info(self, frame_index: int) -> None:
        total_display = self.total_frames if self.total_frames > 0 else 0
        self.frame_info_text.set(f"Кадр: {frame_index} / {total_display}")

    def _update_risk_accent(self, risk_value: int) -> None:
        if risk_value >= 70:
            bg = "#f7d9d4"
            fg = self.colors["danger"]
        elif risk_value >= 40:
            bg = "#f7ead2"
            fg = self.colors["warning"]
        else:
            bg = "#dfeee4"
            fg = self.colors["success"]

        self.risk_value_label.configure(background=bg, foreground=fg)
        self.risk_badge.configure(background=bg, foreground=fg)

        if risk_value >= 70:
            badge_text = "ВЫСОКИЙ"
        elif risk_value >= 40:
            badge_text = "СРЕДНИЙ"
        else:
            badge_text = "НИЗКИЙ"

        self.risk_badge.configure(text=badge_text)
        self._draw_risk_meter(risk_value, fg)

    def _draw_risk_meter(self, risk_value: int, fill_color: str) -> None:
        self.risk_meter.delete("all")
        width = max(self.risk_meter.winfo_width(), 220)
        height = 14
        self.risk_meter.create_rectangle(0, 2, width, height, fill="#dbe4ee", outline="")
        fill_width = int(width * max(0, min(100, risk_value)) / 100)
        if fill_width > 0:
            self.risk_meter.create_rectangle(0, 2, fill_width, height, fill=fill_color, outline="")
