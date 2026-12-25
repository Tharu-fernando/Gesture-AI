"""AI Auto Framing view for GestureVoice (Face Detection, Centering, Single/Group/Smart/Manual)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.services.auto_framing_engine import AutoFramingStatus
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


class _FramingPreviewCanvas(QWidget):
    """Displays the live framed webcam output alongside a crisp mini crop-radar overlay."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._frame: QImage | None = None
        self._caption: str = ""
        self._status: AutoFramingStatus = AutoFramingStatus()
        self._mirror: bool = False
        self.setMinimumHeight(280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_mirror(self, mirror: bool) -> None:
        self._mirror = bool(mirror)
        if self.isVisible():
            self.update()

    def set_frame(self, image: QImage, fps: float, resolution: str) -> None:
        self._frame = image
        self._caption = f"LIVE  •  {fps:0.0f} FPS  •  {resolution}  •  Zoom {self._status.current_zoom:.2f}×"
        self.update()

    def set_status(self, status: AutoFramingStatus) -> None:
        self._status = status
        if self.isVisible():
            self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(self.rect())
        p.fillRect(rect, QColor("#070B14"))

        if self._frame is not None and not self._frame.isNull():
            iw, ih = self._frame.width(), self._frame.height()
            scale = min(rect.width() / max(1, iw), rect.height() / max(1, ih))
            dw, dh = iw * scale, ih * scale
            target = QRectF(rect.center().x() - dw / 2, rect.center().y() - dh / 2, dw, dh)
            p.drawImage(target, self._frame)
        else:
            p.setPen(QColor(COLORS["text_secondary"]))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Waiting for live webcam feed...")

        # Mini crop & face-tracking radar in top-right (UI-only preview; never in Virtual Cam/Pop-Out)
        rw, rh = 136.0, 76.0
        radar = QRectF(rect.right() - rw - 12, rect.top() + 12, rw, rh)
        p.setPen(QPen(QColor("#334155"), 1.0))
        p.setBrush(QColor(9, 13, 22, 210))
        p.drawRoundedRect(radar, 6, 6)

        # Detected face boxes inside radar (mirror horizontally when preview is mirrored)
        for fx, fy, fw, fh in self._status.faces:
            draw_fx = (1.0 - fx - fw) if self._mirror else fx
            frect = QRectF(radar.left() + draw_fx * rw, radar.top() + fy * rh, fw * rw, fh * rh)
            p.setPen(QPen(QColor(COLORS["accent_voice"]), 1.4))
            p.setBrush(QColor(167, 139, 250, 55))
            p.drawRect(frect)

        # Active digital crop window inside radar
        cx0, cy0, cw, ch = self._status.crop_rect
        draw_cx0 = (1.0 - cx0 - cw) if self._mirror else cx0
        crect = QRectF(radar.left() + draw_cx0 * rw, radar.top() + cy0 * rh, cw * rw, ch * rh)
        crop_col = QColor(COLORS["accent_fusion"] if self._status.enabled else "#64748B")
        p.setPen(QPen(crop_col, 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(crect)

        if self._caption:
            bar = QRectF(10, rect.bottom() - 32, rect.width() - 20, 24)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(9, 13, 22, 205))
            p.drawRoundedRect(bar, 6, 6)
            p.setPen(QColor("#E2E8F0"))
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            p.drawText(bar.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._caption)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(COLORS["border"]), 1.2))
        p.drawRoundedRect(rect.adjusted(0.6, 0.6, -0.6, -0.6), 10, 10)
        p.end()


class AutoFramingView(QWidget):
    """AI Auto Framing control & live framing preview page."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._enabled: bool = False
        self._mode: str = "smart"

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

        title = QLabel("AI Auto Framing")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Keeps your face centred in video calls. Not needed for hand control.")
        subtitle.setObjectName("MutedLabel")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Status indicators bar
        status_card = QFrame()
        status_card.setObjectName("SubCard")
        s_row = QHBoxLayout(status_card)
        s_row.setContentsMargins(14, 10, 14, 10)
        s_row.setSpacing(16)
        self.state_lbl = QLabel("Status: Off (Manual)")
        self.state_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-weight: 700;")
        self.people_lbl = QLabel("People Detected: 0")
        self.zoom_stat_lbl = QLabel("Zoom: 1.00×")
        self.detector_lbl = QLabel("Detector: MediaPipe BlazeFace")
        self.detector_lbl.setObjectName("MutedLabel")
        for lbl in (self.state_lbl, self.people_lbl, self.zoom_stat_lbl):
            s_row.addWidget(lbl)
        s_row.addStretch()
        s_row.addWidget(self.detector_lbl)
        layout.addWidget(status_card)

        cols = QHBoxLayout()
        cols.setSpacing(14)
        cols.addWidget(self._build_controls_card(), 10)
        cols.addWidget(self._build_preview_card(), 14)
        layout.addLayout(cols, 1)

        controller.auto_framing_status_changed.connect(self._on_status_updated)
        controller.settings_changed.connect(lambda s: self.preview.set_mirror(s.mirror_camera))
        self.preview.set_mirror(controller.settings.mirror_camera)
        self._sync_ui(controller.auto_framing_status)

    def _build_controls_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        card.setMinimumWidth(0)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        hdr = QLabel("Auto Framing Controls")
        hdr.setObjectName("SectionTitle")
        lay.addWidget(hdr)

        # Master Enable / Disable button
        self.enable_btn = QPushButton("Enable Auto Framing")
        self.enable_btn.setObjectName("PrimaryButton")
        self.enable_btn.setCheckable(True)
        self.enable_btn.clicked.connect(self._on_enable_toggled)
        lay.addWidget(self.enable_btn)

        # Mode selector
        mode_lbl = QLabel("Framing Mode")
        mode_lbl.setObjectName("MutedLabel")
        lay.addWidget(mode_lbl)

        self._mode_btns: dict[str, QPushButton] = {}
        for key, label, tip in [
            ("smart", "Smart Auto Mode", "Automatically switches between Single Person and Group Mode."),
            ("single", "Single Person Mode", "Focuses on the primary speaker and keeps them centered."),
            ("group", "Group Mode", "Keeps all detected people comfortably inside the frame."),
            ("manual", "Manual Mode", "Disables automatic framing and uses the original full camera frame."),
        ]:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, m=key: self._on_mode_selected(m))
            lay.addWidget(btn)
            self._mode_btns[key] = btn

        # Face Centering toggle
        self.centering_chk = QCheckBox("Enable Face Centering (natural headroom)")
        self.centering_chk.setToolTip("Keep your face smoothly centered with natural broadcast headroom.")
        self.centering_chk.setChecked(True)
        self.centering_chk.toggled.connect(lambda v: self.controller.configure_auto_framing(face_centering=v))
        lay.addWidget(self.centering_chk)

        # Max Zoom slider (1.0x .. 2.2x)
        init_zoom = max(1.0, min(2.2, float(getattr(self.controller.settings, "af_max_zoom", 1.6))))
        zoom_box = QFrame()
        zoom_box.setObjectName("SubCard")
        z_lay = QVBoxLayout(zoom_box)
        z_lay.setContentsMargins(12, 10, 12, 10)
        z_lay.setSpacing(6)
        z_top = QHBoxLayout()
        z_top.addWidget(QLabel("Maximum Digital Zoom:"))
        self.zoom_val_lbl = QLabel(f"{init_zoom:.2f}×")
        self.zoom_val_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-weight: 700;")
        z_top.addStretch()
        z_top.addWidget(self.zoom_val_lbl)
        z_lay.addLayout(z_top)

        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(10, 22)  # 1.0x .. 2.2x
        self.zoom_slider.setValue(int(round(init_zoom * 10)))
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        z_lay.addWidget(self.zoom_slider)
        lay.addWidget(zoom_box)

        lay.addStretch()

        voice_note = QLabel(
            'Voice commands: "Enable Auto Framing" · "Disable Auto Framing" · "Enable Face Centering" · '
            '"Enable Group Mode" · "Enable Single Person Mode" · "Enable Smart Auto Mode".'
        )
        voice_note.setObjectName("MutedLabel")
        voice_note.setWordWrap(True)
        lay.addWidget(voice_note)

        self.error_lbl = QLabel("")
        self.error_lbl.setStyleSheet(f"color: {COLORS['accent_danger']}; font-weight: 600;")
        self.error_lbl.setWordWrap(True)
        lay.addWidget(self.error_lbl)
        return card

    def _build_preview_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        card.setMinimumWidth(0)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        hdr = QLabel("Live Auto Framing Preview")
        hdr.setObjectName("SectionTitle")
        top.addWidget(hdr, 1)
        pop_btn = QPushButton("Open Stream Pop-Out")
        pop_btn.clicked.connect(self.controller.open_stream_popout)
        top.addWidget(pop_btn)
        lay.addLayout(top)

        self.preview = _FramingPreviewCanvas()
        lay.addWidget(self.preview, 1)

        note = QLabel(
            "Top-right radar shows detected faces (violet) and the active digital crop window (green) for preview only — "
            "OBS Virtual Camera and Stream Pop-Out receive clean video with zero overlays."
        )
        note.setObjectName("MutedLabel")
        note.setWordWrap(True)
        lay.addWidget(note)
        return card

    # --- Handlers ---

    def scroll_to_top(self) -> None:
        self._scroll.verticalScrollBar().setValue(0)

    def _on_enable_toggled(self, checked: bool) -> None:
        if checked and self._mode == "manual":
            self.controller.configure_auto_framing(enabled=True, mode="smart")
        else:
            self.controller.configure_auto_framing(enabled=checked)

    def _on_mode_selected(self, mode: str) -> None:
        if mode == "manual":
            self.controller.configure_auto_framing(enabled=False, mode="manual")
        else:
            self.controller.configure_auto_framing(enabled=True, mode=mode)

    def _on_zoom_changed(self, raw_val: int) -> None:
        z = raw_val / 10.0
        self.zoom_val_lbl.setText(f"{z:.2f}×")
        self.controller.configure_auto_framing(max_zoom=z)

    def on_live_frame(self, image: QImage, fps: float, resolution: str) -> None:
        if self.isVisible():
            self.preview.set_frame(image, fps, resolution)

    def _on_status_updated(self, status: AutoFramingStatus) -> None:
        self.preview.set_status(status)
        self._sync_ui(status)

    def _sync_ui(self, st: AutoFramingStatus) -> None:
        self._enabled = st.enabled
        self._mode = st.mode

        self.enable_btn.blockSignals(True)
        self.enable_btn.setChecked(st.enabled and st.mode != "manual")
        self.enable_btn.setText("Auto Framing: ON (Click to Disable)" if (st.enabled and st.mode != "manual") else "Enable Auto Framing")
        self.enable_btn.setObjectName("FusionButton" if (st.enabled and st.mode != "manual") else "PrimaryButton")
        self.enable_btn.style().unpolish(self.enable_btn)
        self.enable_btn.style().polish(self.enable_btn)
        self.enable_btn.blockSignals(False)

        for key, btn in self._mode_btns.items():
            active = key == st.mode
            btn.blockSignals(True)
            btn.setChecked(active)
            btn.setObjectName("PrimaryButton" if active else "")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            btn.blockSignals(False)

        self.centering_chk.blockSignals(True)
        self.centering_chk.setChecked(st.face_centering)
        self.centering_chk.blockSignals(False)

        self.state_lbl.setText(f"Status: {st.tracking_state}")
        self.state_lbl.setStyleSheet(
            f"color: {COLORS['accent_fusion'] if st.enabled and st.mode != 'manual' else COLORS['accent_vision']}; font-weight: 700;"
        )
        self.people_lbl.setText(f"People Detected: {st.face_count}")
        self.zoom_stat_lbl.setText(f"Zoom: {st.current_zoom:.2f}×")
        self.detector_lbl.setText(f"Detector: {st.detector_name}")
        self.error_lbl.setText(st.error)
