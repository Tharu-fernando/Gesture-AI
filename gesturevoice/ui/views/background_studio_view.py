"""AI Background Studio view for GestureVoice (Blur, Custom Image, Custom Video, Removal)."""

from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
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

from gesturevoice.services.background_engine import (
    BackgroundStatus,
    inspect_image_quality,
    load_image_rgb,
)
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS

_REMOVE_BG_PRESETS: list[tuple[str, tuple[int, int, int]]] = [
    ("Studio Dark (#0B1120)", (11, 17, 32)),
    ("Chroma Green (#00B140)", (0, 177, 64)),
    ("Pure Black (#000000)", (0, 0, 0)),
    ("Pure White (#FFFFFF)", (255, 255, 255)),
    ("Custom Color...", (11, 17, 32)),
]


class _PreviewCanvas(QWidget):
    """Renders either a staged background asset (image/video/checkerboard) or a live webcam preview."""

    def __init__(self, placeholder: str, checkerboard: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._placeholder = placeholder
        self._checkerboard = checkerboard
        self._solid_color: QColor | None = None
        self._image: QImage | None = None
        self._caption: str = ""
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, image: QImage | None, caption: str = "") -> None:
        self._image = image
        self._solid_color = None
        self._checkerboard = False
        self._caption = caption
        self.update()

    def set_checkerboard(self, fallback_rgb: tuple[int, int, int], caption: str = "") -> None:
        self._image = None
        self._checkerboard = True
        self._solid_color = QColor(*fallback_rgb)
        self._caption = caption
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._image = None
        self._checkerboard = False
        self._solid_color = None
        self._caption = ""
        self._placeholder = text
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(self.rect())
        p.fillRect(rect, QColor("#070B14"))

        if self._image is not None and not self._image.isNull():
            iw, ih = self._image.width(), self._image.height()
            scale = min(rect.width() / max(1, iw), rect.height() / max(1, ih))
            dw, dh = iw * scale, ih * scale
            target = QRectF(rect.center().x() - dw / 2, rect.center().y() - dh / 2, dw, dh)
            p.drawImage(target, self._image)
        elif self._checkerboard:
            tile = 16
            for y in range(0, int(rect.height()), tile):
                for x in range(0, int(rect.width()), tile):
                    dark = ((x // tile) + (y // tile)) % 2 == 0
                    p.fillRect(x, y, tile, tile, QColor("#1E293B" if dark else "#0F172A"))
            if self._solid_color is not None:
                swatch = QRectF(rect.right() - 126, rect.top() + 10, 116, 26)
                p.setPen(QPen(QColor("#CBD5E1"), 1.0))
                p.setBrush(self._solid_color)
                p.drawRoundedRect(swatch, 6, 6)
                p.setPen(QColor("#FFFFFF" if self._solid_color.lightness() < 140 else "#0F172A"))
                p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                p.drawText(swatch, Qt.AlignmentFlag.AlignCenter, "RGB Fallback")
        else:
            p.setPen(QColor(COLORS["text_secondary"]))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(rect.adjusted(16, 16, -16, -16), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder)

        if self._caption:
            bar = QRectF(8, rect.bottom() - 30, rect.width() - 16, 22)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(9, 13, 22, 200))
            p.drawRoundedRect(bar, 6, 6)
            p.setPen(QColor("#E2E8F0"))
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            p.drawText(bar.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._caption)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(COLORS["border"]), 1.2))
        p.drawRoundedRect(rect.adjusted(0.6, 0.6, -0.6, -0.6), 10, 10)
        p.end()


class BackgroundStudioView(QWidget):
    """AI Background Studio: configure, preview, and apply Blur, Image, Video, or Removal."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller

        # Initialize staged selection from persisted AppSettings
        s = controller.settings
        self._staged_mode: str = s.bg_mode if s.bg_mode in ("none", "blur", "image", "video", "remove") else "none"
        self._staged_blur: str = s.bg_blur_strength if s.bg_blur_strength in ("low", "medium", "strong") else "medium"
        self._staged_image_path: str = s.bg_source_path if s.bg_mode == "image" else ""
        self._staged_video_path: str = s.bg_source_path if s.bg_mode == "video" else ""
        self._staged_remove_color: tuple[int, int, int] = (s.bg_remove_r, s.bg_remove_g, s.bg_remove_b)
        self._video_paused: bool = False
        self._comparing_before: bool = False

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

        # Page header
        title = QLabel("AI Background Studio")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Replace, blur, or remove your webcam background in real time — streams cleanly to OBS Virtual Camera & Stream Pop-Out"
        )
        subtitle.setObjectName("MutedLabel")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Status strip
        status_card = QFrame()
        status_card.setObjectName("SubCard")
        s_row = QHBoxLayout(status_card)
        s_row.setContentsMargins(14, 10, 14, 10)
        self.live_status_lbl = QLabel("Active Background: Original Camera Background")
        self.live_status_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-weight: 600;")
        self.error_lbl = QLabel("")
        self.error_lbl.setStyleSheet(f"color: {COLORS['accent_danger']}; font-weight: 600;")
        s_row.addWidget(self.live_status_lbl, 1)
        s_row.addWidget(self.error_lbl)
        layout.addWidget(status_card)

        # Two-column workspace: Left Controls | Right Previews
        cols = QHBoxLayout()
        cols.setSpacing(14)
        cols.addWidget(self._build_controls_card(), 11)
        cols.addWidget(self._build_preview_card(), 13)
        layout.addLayout(cols, 1)

        controller.background_status_changed.connect(self._on_background_status)
        self._sync_controls_from_settings()
        self._select_staged_mode(self._staged_mode)

    def _build_controls_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        card.setMinimumWidth(0)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        hdr = QLabel("Background Modes")
        hdr.setObjectName("SectionTitle")
        lay.addWidget(hdr)

        # 1. Mode selector buttons
        mode_row = QHBoxLayout()
        mode_row.setSpacing(4)
        self._mode_btns: dict[str, QPushButton] = {}
        for mode_key, label in [
            ("none", "Original"),
            ("blur", "Blur"),
            ("image", "Image"),
            ("video", "Video"),
            ("remove", "Remove BG"),
        ]:
            btn = QPushButton(label)
            btn.setStyleSheet("padding: 6px 8px; font-size: 12px;")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, m=mode_key: self._select_staged_mode(m))
            mode_row.addWidget(btn)
            self._mode_btns[mode_key] = btn
        lay.addLayout(mode_row)

        # 2. Background Blur options
        self.blur_box = QFrame()
        self.blur_box.setObjectName("SubCard")
        b_lay = QHBoxLayout(self.blur_box)
        b_lay.setContentsMargins(12, 10, 12, 10)
        b_lay.addWidget(QLabel("Blur Strength:"))
        self.blur_combo = QComboBox()
        self.blur_combo.addItems(["Low Blur", "Medium Blur", "Strong Blur"])
        self.blur_combo.setCurrentIndex(1)
        self.blur_combo.currentIndexChanged.connect(self._on_blur_changed)
        b_lay.addWidget(self.blur_combo, 1)
        lay.addWidget(self.blur_box)

        # 3. Custom Image options
        self.image_box = QFrame()
        self.image_box.setObjectName("SubCard")
        i_lay = QVBoxLayout(self.image_box)
        i_lay.setContentsMargins(12, 10, 12, 10)
        i_lay.setSpacing(8)
        i_top = QHBoxLayout()
        self.image_path_lbl = QLabel("No image selected (JPG, JPEG, PNG, WEBP)")
        self.image_path_lbl.setObjectName("MutedLabel")
        self.image_path_lbl.setMinimumWidth(0)
        browse_img_btn = QPushButton("Browse Image...")
        browse_img_btn.clicked.connect(self._browse_image)
        i_top.addWidget(self.image_path_lbl, 1)
        i_top.addWidget(browse_img_btn)
        i_lay.addLayout(i_top)
        lay.addWidget(self.image_box)

        # 4. Custom Video options
        self.video_box = QFrame()
        self.video_box.setObjectName("SubCard")
        v_lay = QVBoxLayout(self.video_box)
        v_lay.setContentsMargins(12, 10, 12, 10)
        v_lay.setSpacing(8)
        v_top = QHBoxLayout()
        self.video_path_lbl = QLabel("No video selected (MP4, MOV, AVI, MKV)")
        self.video_path_lbl.setObjectName("MutedLabel")
        self.video_path_lbl.setMinimumWidth(0)
        browse_vid_btn = QPushButton("Browse Video...")
        browse_vid_btn.clicked.connect(self._browse_video)
        self.video_pause_btn = QPushButton("Pause Video")
        self.video_pause_btn.setEnabled(False)
        self.video_pause_btn.clicked.connect(self._toggle_video_pause)
        v_top.addWidget(self.video_path_lbl, 1)
        v_top.addWidget(browse_vid_btn)
        v_top.addWidget(self.video_pause_btn)
        v_lay.addLayout(v_top)
        lay.addWidget(self.video_box)

        # 5. Remove Background options
        self.remove_box = QFrame()
        self.remove_box.setObjectName("SubCard")
        r_lay = QVBoxLayout(self.remove_box)
        r_lay.setContentsMargins(12, 10, 12, 10)
        r_lay.setSpacing(6)
        r_row = QHBoxLayout()
        r_row.addWidget(QLabel("Virtual Cam RGB Fallback:"))
        self.remove_color_combo = QComboBox()
        self.remove_color_combo.addItems([name for name, _ in _REMOVE_BG_PRESETS])
        self.remove_color_combo.currentIndexChanged.connect(self._on_remove_color_changed)
        r_row.addWidget(self.remove_color_combo, 1)
        r_lay.addLayout(r_row)
        r_note = QLabel(
            "Outputs alpha-transparent RGBA internally; OBS Virtual Camera & Stream Pop-Out use the selected solid fallback color."
        )
        r_note.setObjectName("MutedLabel")
        r_note.setWordWrap(True)
        r_lay.addWidget(r_note)
        lay.addWidget(self.remove_box)

        # 6. Easy Controls: One "Natural Match" switch (ON by default) + one Strength slider
        relight_box = QFrame()
        relight_box.setObjectName("SubCard")
        rl_lay = QVBoxLayout(relight_box)
        rl_lay.setContentsMargins(12, 10, 12, 10)
        rl_lay.setSpacing(6)

        rl_hdr = QHBoxLayout()
        self.relight_chk = QCheckBox("Natural Match")
        self.relight_chk.setChecked(True)
        self.relight_chk.setToolTip(
            "Balances your custom background to match your real room light while protecting natural skin tones."
        )
        self.relight_chk.toggled.connect(self._on_relight_changed)
        rl_hdr.addWidget(self.relight_chk, 1)

        self.before_after_btn = QPushButton("Before / After")
        self.before_after_btn.setCheckable(True)
        self.before_after_btn.setToolTip(
            "Compare the raw background cut-out (Before) with Natural Match enabled (After) without showing your real room."
        )
        self.before_after_btn.toggled.connect(self._on_before_after_toggled)
        rl_hdr.addWidget(self.before_after_btn)
        rl_lay.addLayout(rl_hdr)

        rl_row = QHBoxLayout()
        rl_row.addWidget(QLabel("Strength:"))
        self.relight_slider = QSlider(Qt.Orientation.Horizontal)
        self.relight_slider.setRange(0, 100)
        self.relight_slider.setValue(65)
        self.relight_val_lbl = QLabel("65%")
        self.relight_slider.valueChanged.connect(self._on_relight_changed)
        rl_row.addWidget(self.relight_slider, 1)
        rl_row.addWidget(self.relight_val_lbl)
        rl_lay.addLayout(rl_row)

        # Helpful guidance banners (light direction tip, poor image warning, slow-PC notice)
        self.tip_lbl = QLabel("")
        self.tip_lbl.setStyleSheet(f"color: {COLORS['accent_warning']}; font-size: 11px; font-weight: 600;")
        self.tip_lbl.setWordWrap(True)
        self.tip_lbl.setVisible(False)
        rl_lay.addWidget(self.tip_lbl)

        self.perf_lbl = QLabel("")
        self.perf_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 11px;")
        self.perf_lbl.setWordWrap(True)
        self.perf_lbl.setVisible(False)
        rl_lay.addWidget(self.perf_lbl)

        # Collapsible Advanced options (kept out of the way for simple daily use)
        self.advanced_toggle_btn = QPushButton("Advanced ▸")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.setFlat(True)
        self.advanced_toggle_btn.setStyleSheet(
            f"text-align: left; color: {COLORS['text_muted']}; font-size: 11px; padding: 2px 0;"
        )
        self.advanced_toggle_btn.toggled.connect(self._toggle_advanced)
        rl_lay.addWidget(self.advanced_toggle_btn)

        self.advanced_box = QFrame()
        self.advanced_box.setVisible(False)
        adv_lay = QVBoxLayout(self.advanced_box)
        adv_lay.setContentsMargins(6, 4, 4, 2)
        adv_lay.setSpacing(4)
        self.adv_edge_chk = QCheckBox("Full-resolution edge refinement (sharper hair and fingers)")
        self.adv_decontam_chk = QCheckBox("Remove old room colour from edges")
        self.adv_soften_chk = QCheckBox("Slightly soften sharp backgrounds to match webcam")
        self.adv_noise_chk = QCheckBox("Match subtle webcam grain on static images")
        self.adv_auto_quality_chk = QCheckBox("Automatically lower quality on slow PCs")
        for chk in (
            self.adv_edge_chk,
            self.adv_decontam_chk,
            self.adv_soften_chk,
            self.adv_noise_chk,
            self.adv_auto_quality_chk,
        ):
            chk.setChecked(True)
            chk.toggled.connect(self._on_advanced_changed)
            adv_lay.addWidget(chk)
        rl_lay.addWidget(self.advanced_box)
        lay.addWidget(relight_box)

        lay.addStretch()

        # Primary action buttons
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.apply_btn = QPushButton("Apply Background")
        self.apply_btn.setObjectName("PrimaryButton")
        self.apply_btn.clicked.connect(self._apply_staged)

        self.remove_selected_btn = QPushButton("Remove Selected")
        self.remove_selected_btn.clicked.connect(self._remove_selected_asset)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setObjectName("DangerButton")
        self.reset_btn.clicked.connect(self._reset_background)

        actions.addWidget(self.apply_btn, 2)
        actions.addWidget(self.remove_selected_btn, 1)
        actions.addWidget(self.reset_btn, 1)
        lay.addLayout(actions)

        # Voice tips & priority note
        tip = QLabel(
            'Voice commands: "Blur background" · "Low / Medium / Strong blur" · "Remove background" · '
            '"Reset background" · "Pause / Resume background video".\n'
            "Priority: Empty Background Capture & Invisibility Cloak automatically take priority when active; "
            "hand gestures always track the raw unedited camera frame."
        )
        tip.setObjectName("MutedLabel")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        return card

    def _build_preview_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        card.setMinimumWidth(0)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        hdr_row = QHBoxLayout()
        hdr = QLabel("Background Preview & Live Output")
        hdr.setObjectName("SectionTitle")
        hdr_row.addWidget(hdr, 1)

        popout_btn = QPushButton("Open Stream Pop-Out")
        popout_btn.clicked.connect(self.controller.open_stream_popout)
        hdr_row.addWidget(popout_btn)
        lay.addLayout(hdr_row)

        staged_lbl = QLabel("STAGED BACKGROUND PREVIEW (BEFORE APPLYING)")
        staged_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 10px; font-weight: 700;")
        lay.addWidget(staged_lbl)
        self.staged_preview = _PreviewCanvas("Original camera background (no replacement)")
        lay.addWidget(self.staged_preview, 1)

        live_lbl = QLabel("LIVE WEBCAM OUTPUT (SENT TO VIRTUAL CAM & STREAM POP-OUT)")
        live_lbl.setStyleSheet(f"color: {COLORS['accent_fusion']}; font-size: 10px; font-weight: 700;")
        lay.addWidget(live_lbl)
        self.live_preview = _PreviewCanvas("Waiting for live webcam feed...")
        lay.addWidget(self.live_preview, 1)

        return card

    # --- UI Interactions ---

    def scroll_to_top(self) -> None:
        self._scroll.verticalScrollBar().setValue(0)

    def _select_staged_mode(self, mode: str) -> None:
        self._staged_mode = mode
        for key, btn in self._mode_btns.items():
            btn.blockSignals(True)
            btn.setChecked(key == mode)
            btn.setObjectName("PrimaryButton" if key == mode else "")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            btn.blockSignals(False)

        self.blur_box.setVisible(mode == "blur")
        self.image_box.setVisible(mode == "image")
        self.video_box.setVisible(mode == "video")
        self.remove_box.setVisible(mode == "remove")
        self._refresh_staged_preview()

    def _sync_controls_from_settings(self) -> None:
        """Populate UI widgets from persisted AppSettings without triggering redundant writes."""
        s = self.controller.settings
        for w in (
            self.blur_combo,
            self.relight_chk,
            self.relight_slider,
            self.adv_edge_chk,
            self.adv_decontam_chk,
            self.adv_soften_chk,
            self.adv_noise_chk,
            self.adv_auto_quality_chk,
        ):
            w.blockSignals(True)
        try:
            blur_idx = {"low": 0, "medium": 1, "strong": 2}.get(self._staged_blur, 1)
            self.blur_combo.setCurrentIndex(blur_idx)
            self.relight_chk.setChecked(bool(s.bg_natural_match))
            val = max(0, min(100, int(s.bg_natural_match_strength)))
            self.relight_slider.setValue(val)
            self.relight_val_lbl.setText(f"{val}%")
            self.adv_edge_chk.setChecked(bool(s.bg_edge_refine))
            self.adv_decontam_chk.setChecked(bool(s.bg_decontaminate))
            self.adv_soften_chk.setChecked(bool(s.bg_match_soften))
            self.adv_noise_chk.setChecked(bool(s.bg_match_noise))
            self.adv_auto_quality_chk.setChecked(bool(s.bg_auto_quality))
            if self._staged_image_path:
                self.image_path_lbl.setText(Path(self._staged_image_path).name)
            if self._staged_video_path:
                self.video_path_lbl.setText(Path(self._staged_video_path).name)
        finally:
            for w in (
                self.blur_combo,
                self.relight_chk,
                self.relight_slider,
                self.adv_edge_chk,
                self.adv_decontam_chk,
                self.adv_soften_chk,
                self.adv_noise_chk,
                self.adv_auto_quality_chk,
            ):
                w.blockSignals(False)

    def _toggle_advanced(self, expanded: bool) -> None:
        self.advanced_box.setVisible(expanded)
        self.advanced_toggle_btn.setText("Advanced ▾" if expanded else "Advanced ▸")

    def _on_before_after_toggled(self, show_before: bool) -> None:
        self._comparing_before = bool(show_before)
        if show_before:
            self.before_after_btn.setText("Showing: Before")
            self.controller.set_background_natural_match(enabled=False, persist=False)
        else:
            self.before_after_btn.setText("Before / After")
            self.controller.set_background_natural_match(
                enabled=self.relight_chk.isChecked(),
                strength_pct=self.relight_slider.value(),
                persist=False,
            )

    def _on_relight_changed(self, *_args) -> None:
        val = self.relight_slider.value()
        self.relight_val_lbl.setText(f"{val}%")
        if self._comparing_before:
            self.before_after_btn.blockSignals(True)
            self.before_after_btn.setChecked(False)
            self.before_after_btn.setText("Before / After")
            self.before_after_btn.blockSignals(False)
            self._comparing_before = False
        self.controller.set_background_natural_match(
            enabled=self.relight_chk.isChecked(),
            strength_pct=val,
            persist=True,
        )

    def _on_advanced_changed(self, *_args) -> None:
        self.controller.set_background_advanced(
            match_soften=self.adv_soften_chk.isChecked(),
            match_noise=self.adv_noise_chk.isChecked(),
            edge_refine=self.adv_edge_chk.isChecked(),
            decontaminate=self.adv_decontam_chk.isChecked(),
            auto_quality_scaling=self.adv_auto_quality_chk.isChecked(),
        )

    def _on_blur_changed(self, idx: int) -> None:
        self._staged_blur = ("low", "medium", "strong")[max(0, min(2, idx))]
        self._refresh_staged_preview()

    def _on_remove_color_changed(self, idx: int) -> None:
        if idx == len(_REMOVE_BG_PRESETS) - 1:
            col = QColorDialog.getColor(QColor(*self._staged_remove_color), self, "Select Fallback Background Color")
            if col.isValid():
                self._staged_remove_color = (col.red(), col.green(), col.blue())
        elif 0 <= idx < len(_REMOVE_BG_PRESETS):
            self._staged_remove_color = _REMOVE_BG_PRESETS[idx][1]
        self._refresh_staged_preview()

    def _browse_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Background Image",
            "",
            "Images (*.jpg *.jpeg *.png *.webp);;All Files (*.*)",
        )
        if not path:
            return
        self._staged_image_path = path
        self.image_path_lbl.setText(Path(path).name)
        self._select_staged_mode("image")

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Background Video",
            "",
            "Videos (*.mp4 *.mov *.avi *.mkv *.webm);;All Files (*.*)",
        )
        if not path:
            return
        self._staged_video_path = path
        self.video_path_lbl.setText(Path(path).name)
        self._select_staged_mode("video")

    def _refresh_staged_preview(self) -> None:
        self.error_lbl.setText("")
        mode = self._staged_mode
        if mode == "none":
            self.staged_preview.set_placeholder("Original webcam background — click 'Apply Background' or 'Reset' to restore.")
        elif mode == "blur":
            label = {"low": "Low", "medium": "Medium", "strong": "Strong"}.get(self._staged_blur, "Medium")
            self.staged_preview.set_placeholder(
                f"AI Background Blur ({label}) ready.\nClick 'Apply Background' to blur your background while keeping you sharp."
            )
        elif mode == "remove":
            self.staged_preview.set_checkerboard(
                self._staged_remove_color,
                "AI Background Removal (RGBA alpha + RGB fallback)",
            )
        elif mode == "image":
            if not self._staged_image_path:
                self.staged_preview.set_placeholder("Click 'Browse Image...' to choose a JPG, JPEG, PNG, or WEBP background.")
                return
            try:
                rgb = load_image_rgb(self._staged_image_path)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                self.staged_preview.set_image(qimg, f"Image: {Path(self._staged_image_path).name} ({w}×{h})")
                img_warn = inspect_image_quality(rgb)
                self.tip_lbl.setText(img_warn)
                self.tip_lbl.setVisible(bool(img_warn))
            except Exception as exc:
                self.error_lbl.setText(str(exc))
                self.staged_preview.set_placeholder(f"Preview unavailable: {exc}")
        elif mode == "video":
            if not self._staged_video_path:
                self.staged_preview.set_placeholder("Click 'Browse Video...' to choose an MP4 or MOV looping video background.")
                return
            cap = cv2.VideoCapture(self._staged_video_path)
            ok, bgr = cap.read() if cap.isOpened() else (False, None)
            fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
            cap.release()
            if ok and bgr is not None and bgr.size > 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                self.staged_preview.set_image(
                    qimg, f"Video: {Path(self._staged_video_path).name} ({w}×{h} @ {fps:.0f} FPS)"
                )
            else:
                msg = f"Cannot decode video '{Path(self._staged_video_path).name}' (unsupported codec or corrupt file)."
                self.error_lbl.setText(msg)
                self.staged_preview.set_placeholder(msg)

    def _apply_staged(self) -> None:
        self.error_lbl.setText("")
        mode = self._staged_mode
        if mode == "none":
            self.controller.reset_background_effect()
            return
        if mode == "blur":
            self.controller.set_background_effect("blur", blur_strength=self._staged_blur)
            return
        if mode == "image":
            if not self._staged_image_path:
                self.error_lbl.setText("Please select an image first.")
                return
            self.controller.set_background_effect("image", source_path=self._staged_image_path)
            return
        if mode == "video":
            if not self._staged_video_path:
                self.error_lbl.setText("Please select a video first.")
                return
            self.controller.set_background_effect("video", source_path=self._staged_video_path)
            return
        if mode == "remove":
            self.controller.set_background_effect("remove", remove_bg_color=self._staged_remove_color)

    def _remove_selected_asset(self) -> None:
        if self._staged_mode == "image":
            self._staged_image_path = ""
            self.image_path_lbl.setText("No image selected (JPG, JPEG, PNG, WEBP)")
        elif self._staged_mode == "video":
            self._staged_video_path = ""
            self.video_path_lbl.setText("No video selected (MP4, MOV, AVI, MKV)")
            self.video_pause_btn.setEnabled(False)
        self.controller.reset_background_effect()
        self._refresh_staged_preview()

    def _reset_background(self) -> None:
        self._comparing_before = False
        self.before_after_btn.blockSignals(True)
        self.before_after_btn.setChecked(False)
        self.before_after_btn.setText("Before / After")
        self.before_after_btn.blockSignals(False)
        self.relight_chk.blockSignals(True)
        self.relight_slider.blockSignals(True)
        self.relight_chk.setChecked(True)
        self.relight_slider.setValue(65)
        self.relight_val_lbl.setText("65%")
        self.relight_chk.blockSignals(False)
        self.relight_slider.blockSignals(False)
        self.controller.set_background_natural_match(enabled=True, strength_pct=65, persist=True)
        self.controller.reset_background_effect()
        self.tip_lbl.setVisible(False)
        self.perf_lbl.setVisible(False)
        self._select_staged_mode("none")

    def _toggle_video_pause(self) -> None:
        self.controller.toggle_background_video_pause()

    # --- Live Worker Feedback ---

    def on_live_frame(self, image: QImage, fps: float, resolution: str) -> None:
        if self.isVisible():
            self.live_preview.set_image(image, f"LIVE  •  {fps:0.0f} FPS  •  {resolution}")

    def _on_background_status(self, status: BackgroundStatus) -> None:
        self._video_paused = status.video_paused
        self.video_pause_btn.setEnabled(status.mode == "video")
        self.video_pause_btn.setText("Resume Video" if status.video_paused else "Pause Video")

        if status.error:
            self.error_lbl.setText(status.error)
        else:
            self.error_lbl.setText("")

        # Show helpful lighting direction tip or poor image warning
        tips = [t for t in (status.lighting_tip, status.image_warning) if t]
        if tips:
            self.tip_lbl.setText("  •  ".join(tips))
            self.tip_lbl.setVisible(True)
        elif self._staged_mode != "image":
            self.tip_lbl.setVisible(False)

        if status.performance_notice:
            self.perf_lbl.setText(status.performance_notice)
            self.perf_lbl.setVisible(True)
        else:
            self.perf_lbl.setVisible(False)

        if status.yielded_to_invisibility:
            self.live_status_lbl.setText("Active Background: Paused (Capturing empty room background...)")
            self.live_status_lbl.setStyleSheet(f"color: {COLORS['accent_warning']}; font-weight: 600;")
            return

        labels = {
            "none": "Original Camera Background",
            "blur": f"AI Background Blur ({status.blur_strength.title()})",
            "image": f"Custom Image ({Path(status.source_path).name})" if status.source_path else "Custom Image",
            "video": (
                f"Custom Video ({Path(status.source_path).name}) — {'Paused' if status.video_paused else 'Playing'}"
                if status.source_path
                else "Custom Video"
            ),
            "remove": "AI Background Removal (Alpha RGBA + Solid RGB Fallback)",
        }
        self.live_status_lbl.setText(f"Active Background: {labels.get(status.mode, status.mode)}")
        self.live_status_lbl.setStyleSheet(
            f"color: {COLORS['accent_fusion'] if status.active else COLORS['accent_vision']}; font-weight: 600;"
        )
