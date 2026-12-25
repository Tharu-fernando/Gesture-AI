"""Help & Diagnostics (System Health) view for GestureVoice."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.services.health_monitor import (
    HealthLevel,
    ProcessResourceSampler,
    SystemHealthSnapshot,
    collect_health_snapshot,
    format_sanitized_export_report,
    get_problem_store,
    run_safe_self_check,
)
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS

# Clear five-state palette: Starting (blue), OK (green), Off (neutral grey), Warning (amber), Error (red)
_LEVEL_STYLE: dict[HealthLevel, tuple[str, str, str]] = {
    "Starting": ("#172554", "#93C5FD", "#3B82F6"),
    "OK": ("#064E3B", "#6EE7B7", "#34D399"),
    "Off": ("#1E293B", "#CBD5E1", "#475569"),
    "Warning": ("#451A03", "#FCD34D", "#F59E0B"),
    "Error": ("#450A0A", "#FCA5A5", "#EF4444"),
}


class SystemHealthView(QWidget):
    """Help & Diagnostics view: truthful component status, real measured metrics, fix buttons & PII-free export."""

    action_requested = Signal(str)  # "settings_camera" | "settings_mic" | "settings_voice" | "retry_hand_tracker" | ...

    def __init__(
        self,
        controller: AppController,
        get_workers_fn: Callable[[], tuple[object | None, object | None]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self._get_workers_fn = get_workers_fn or (lambda: (None, None))
        self._sampler = ProcessResourceSampler()
        self._problem_store = get_problem_store()
        self._last_snapshot: SystemHealthSnapshot | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self._scroll)

        body = QWidget()
        self._scroll.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 14, 16, 18)
        layout.setSpacing(12)

        # Header + Action Buttons
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(10)
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel("Help & Diagnostics")
        title.setObjectName("PageTitle")
        sub = QLabel("Live measured diagnostics for camera, microphone, hand tracking, voice, virtual camera, and PC load")
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        hdr_col.addWidget(title)
        hdr_col.addWidget(sub)
        hdr_row.addLayout(hdr_col, 1)

        self.run_check_btn = QPushButton("Run Check")
        self.run_check_btn.setObjectName("PrimaryButton")
        self.run_check_btn.setStyleSheet("padding: 6px 10px; font-size: 12px;")
        self.run_check_btn.setToolTip("Verify hardware, AI models, and runtime health (never moves the real mouse)")
        self.run_check_btn.clicked.connect(self.run_health_check)

        self.export_btn = QPushButton("Export Report")
        self.export_btn.setStyleSheet("padding: 6px 10px; font-size: 12px;")
        self.export_btn.setToolTip("Save a diagnostic report with no personal data, speech, typed text, or API keys")
        self.export_btn.clicked.connect(self._export_report_dialog)

        hdr_row.addWidget(self.run_check_btn)
        hdr_row.addWidget(self.export_btn)
        layout.addLayout(hdr_row)

        self.action_notice_lbl = QLabel("")
        self.action_notice_lbl.setVisible(False)
        self.action_notice_lbl.setWordWrap(True)
        self.action_notice_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_surface']}; border: 1px solid {COLORS['accent_fusion']}; "
            f"border-radius: 8px; padding: 8px 12px; font-size: 12px; color: {COLORS['text_primary']};"
        )
        layout.addWidget(self.action_notice_lbl)

        # Real-time Measured Performance KPI Row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self._metric_labels: dict[str, QLabel] = {}
        for key, caption in [
            ("fps", "TRACKING FPS"),
            ("delay", "CURSOR DELAY"),
            ("cpu", "APP CPU"),
            ("ram", "APP MEMORY"),
        ]:
            card = QFrame()
            card.setObjectName("Card")
            card.setMinimumWidth(0)
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(10, 8, 10, 8)
            c_lay.setSpacing(2)
            cap = QLabel(caption)
            cap.setObjectName("MutedLabel")
            cap.setStyleSheet("font-size: 9px; font-weight: 700; letter-spacing: 0.4px;")
            val = QLabel("Measuring...")
            val.setMinimumWidth(0)
            val.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {COLORS['text_primary']};")
            c_lay.addWidget(cap)
            c_lay.addWidget(val)
            kpi_row.addWidget(card, 1)
            self._metric_labels[key] = val
        layout.addLayout(kpi_row)

        # Component Status Card (Camera, Microphone, Hand Tracking, Voice, Virtual Camera)
        comp_card = QFrame()
        comp_card.setObjectName("Card")
        comp_lay = QVBoxLayout(comp_card)
        comp_lay.setContentsMargins(14, 12, 14, 14)
        comp_lay.setSpacing(8)
        comp_hdr = QLabel("Component Status")
        comp_hdr.setObjectName("SectionTitle")
        comp_lay.addWidget(comp_hdr)

        self._comp_grid = QGridLayout()
        self._comp_grid.setSpacing(8)
        comp_lay.addLayout(self._comp_grid)
        self._comp_widgets: dict[str, tuple[QLabel, QLabel, QLabel, QPushButton]] = {}
        self._comp_targets: dict[str, str] = {}
        for idx, name in enumerate(("Camera", "Microphone", "Hand Tracking", "Voice", "Virtual Camera")):
            row_box = QFrame()
            row_box.setObjectName("SubCard")
            row_box.setMinimumWidth(0)
            r_lay = QHBoxLayout(row_box)
            r_lay.setContentsMargins(10, 8, 10, 8)
            r_lay.setSpacing(10)

            badge = QLabel("STARTING")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedSize(72, 24)

            text_col = QVBoxLayout()
            text_col.setSpacing(2)
            name_lbl = QLabel(name)
            name_lbl.setStyleSheet("font-weight: 700; font-size: 13px;")
            detail_lbl = QLabel("Starting...")
            detail_lbl.setObjectName("MutedLabel")
            detail_lbl.setWordWrap(True)
            detail_lbl.setMinimumWidth(0)
            fix_lbl = QLabel("")
            fix_lbl.setWordWrap(True)
            fix_lbl.setMinimumWidth(0)
            fix_lbl.setVisible(False)
            fix_lbl.setStyleSheet(f"color: {COLORS['accent_warning']}; font-size: 11px;")
            text_col.addWidget(name_lbl)
            text_col.addWidget(detail_lbl)
            text_col.addWidget(fix_lbl)

            fix_btn = QPushButton("Fix")
            fix_btn.setStyleSheet("padding: 5px 10px; font-size: 11px;")
            fix_btn.setVisible(False)
            fix_btn.clicked.connect(lambda _=False, n=name: self._trigger_component_action(n))

            r_lay.addWidget(badge)
            r_lay.addLayout(text_col, 1)
            r_lay.addWidget(fix_btn)
            self._comp_grid.addWidget(row_box, idx, 0)
            self._comp_widgets[name] = (badge, detail_lbl, fix_lbl, fix_btn)

        layout.addWidget(comp_card)

        # Recent Problems & How to Fix Card
        prob_card = QFrame()
        prob_card.setObjectName("Card")
        prob_lay = QVBoxLayout(prob_card)
        prob_lay.setContentsMargins(14, 12, 14, 14)
        prob_lay.setSpacing(8)
        prob_hdr = QLabel("Recent Problems & How to Fix")
        prob_hdr.setObjectName("SectionTitle")
        prob_lay.addWidget(prob_hdr)

        self._problems_container = QVBoxLayout()
        self._problems_container.setSpacing(8)
        prob_lay.addLayout(self._problems_container)
        layout.addWidget(prob_card)
        layout.addStretch()

        controller.unified_status_changed.connect(self._on_status_signal)

        # Refresh live real metrics only while visible
        self._timer = QTimer(self)
        self._timer.setInterval(1500)
        self._timer.timeout.connect(self._on_timer_tick)
        self._timer.start()

        self.refresh_metrics()

    def set_workers_provider(self, fn: Callable[[], tuple[object | None, object | None]]) -> None:
        self._get_workers_fn = fn

    def scroll_to_top(self) -> None:
        self._scroll.verticalScrollBar().setValue(0)

    def _trigger_component_action(self, comp_name: str) -> None:
        target = self._comp_targets.get(comp_name, "")
        if not target:
            return
        if target == "retry_hand_tracker":
            self.controller.request_hand_tracker_retry()
            self.action_notice_lbl.setText("Retrying MediaPipe 21-pt hand tracker...")
            self.action_notice_lbl.setVisible(True)
            self.refresh_metrics()
            return
        self.action_requested.emit(target)

    def _on_status_signal(self) -> None:
        if self.isVisible():
            self.refresh_metrics()

    def _on_timer_tick(self) -> None:
        if self.isVisible():
            self.refresh_metrics()

    def refresh_metrics(self) -> SystemHealthSnapshot:
        cam_w, voice_w = self._get_workers_fn()
        snap = collect_health_snapshot(
            self.controller,
            self._sampler,
            camera_worker=cam_w,
            voice_worker=voice_w,
            problem_store=self._problem_store,
        )
        self._apply_snapshot(snap)
        return snap

    def run_health_check(self) -> SystemHealthSnapshot:
        """Run a full safe hardware & AI model check without moving the real mouse."""
        cam_w, voice_w = self._get_workers_fn()
        snap = run_safe_self_check(
            self.controller,
            self._sampler,
            camera_worker=cam_w,
            voice_worker=voice_w,
            problem_store=self._problem_store,
        )
        self._apply_snapshot(snap)
        errs = sum(1 for c in snap.components if c.level == "Error")
        warns = sum(1 for c in snap.components if c.level == "Warning")
        starting = sum(1 for c in snap.components if c.level == "Starting")
        if errs:
            self.action_notice_lbl.setText(f"Health check at {snap.checked_at}: {errs} error(s), {warns} warning(s) found.")
        elif warns:
            self.action_notice_lbl.setText(f"Health check at {snap.checked_at}: {warns} warning(s) need attention.")
        elif starting:
            self.action_notice_lbl.setText(f"Health check at {snap.checked_at}: Devices are still starting...")
        else:
            self.action_notice_lbl.setText(f"Health check at {snap.checked_at}: Everything is OK.")
        self.action_notice_lbl.setVisible(True)
        return snap

    def export_report_text(self) -> str:
        snap = self._last_snapshot or self.refresh_metrics()
        return format_sanitized_export_report(snap)

    def _export_report_dialog(self) -> None:
        report = self.export_report_text()
        default_name = str(Path.home() / "Desktop" / "gesturevoice_health_report.txt")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Sanitized System Health Report",
            default_name,
            "Text Files (*.txt);;All Files (*)",
        )
        if not path:
            return
        try:
            Path(path).write_text(report, encoding="utf-8")
            self.action_notice_lbl.setText("Exported privacy-safe diagnostic report (no personal data included).")
            self.action_notice_lbl.setVisible(True)
        except OSError as exc:
            self.action_notice_lbl.setText(f"Could not save report: {exc}")
            self.action_notice_lbl.setVisible(True)

    def _apply_snapshot(self, snap: SystemHealthSnapshot) -> None:
        self._last_snapshot = snap
        m = snap.metrics
        self._metric_labels["fps"].setText(
            f"{snap.tracking_fps:.1f} FPS" if snap.tracking_fps is not None else "Measuring..."
        )
        self._metric_labels["delay"].setText(
            f"{snap.cursor_delay_ms:.1f} ms" if snap.cursor_delay_ms is not None else "Measuring..."
        )
        self._metric_labels["cpu"].setText(
            f"{m.cpu_pct:.1f}%" if m.cpu_pct is not None else "Measuring..."
        )
        self._metric_labels["ram"].setText(f"{m.rss_mb:.1f} MB ({m.thread_count} thr)")

        for comp in snap.components:
            quad = self._comp_widgets.get(comp.name)
            if quad is None:
                continue
            badge, detail_lbl, fix_lbl, fix_btn = quad
            bg, fg, border = _LEVEL_STYLE[comp.level]
            badge.setText(comp.level.upper())
            badge.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
                "border-radius: 12px; font-size: 10px; font-weight: 700;"
            )
            detail_lbl.setText(comp.detail)
            if comp.fix_tip:
                fix_lbl.setText(f"How to fix: {comp.fix_tip}")
                fix_lbl.setVisible(True)
            else:
                fix_lbl.setVisible(False)
            if comp.action_label and comp.action_target:
                self._comp_targets[comp.name] = comp.action_target
                fix_btn.setText(comp.action_label)
                fix_btn.setVisible(True)
            else:
                self._comp_targets.pop(comp.name, None)
                fix_btn.setVisible(False)

        while self._problems_container.count():
            item = self._problems_container.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not snap.recent_problems:
            ok_lbl = QLabel("No recent problems recorded.")
            ok_lbl.setObjectName("MutedLabel")
            self._problems_container.addWidget(ok_lbl)
        else:
            for prob in snap.recent_problems[:8]:
                box = QFrame()
                box.setObjectName("SubCard")
                b_lay = QHBoxLayout(box)
                b_lay.setContentsMargins(12, 8, 12, 8)
                b_lay.setSpacing(10)
                tcol = QVBoxLayout()
                tcol.setSpacing(2)
                head = QLabel(f"[{prob.timestamp}] {prob.component} ({prob.severity}): {prob.summary}")
                head.setWordWrap(True)
                head.setStyleSheet(
                    f"font-weight: 600; font-size: 12px; color: {COLORS['accent_danger'] if prob.severity == 'Error' else COLORS['accent_warning']};"
                )
                tip = QLabel(f"How to fix: {prob.fix_tip}")
                tip.setWordWrap(True)
                tip.setObjectName("MutedLabel")
                tcol.addWidget(head)
                tcol.addWidget(tip)
                b_lay.addLayout(tcol, 1)
                if prob.action_label and prob.action_target:
                    pbtn = QPushButton(prob.action_label)
                    if prob.action_target == "retry_hand_tracker":
                        pbtn.clicked.connect(self.controller.request_hand_tracker_retry)
                    else:
                        pbtn.clicked.connect(lambda _=False, t=prob.action_target: self.action_requested.emit(t))
                    b_lay.addWidget(pbtn)
                self._problems_container.addWidget(box)
