"""Theme palette and Qt stylesheet for GestureVoice."""

from __future__ import annotations

COLORS = {
    "bg_root": "#090D16",
    "bg_sidebar": "#0D1320",
    "bg_surface": "#121A2B",
    "bg_card": "#162033",
    "bg_card_hover": "#1C2840",
    "bg_input": "#0E1525",
    "border": "#22304A",
    "border_subtle": "#1A253B",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent_vision": "#22D3EE",       # Cyan for Camera / Hand Gestures
    "accent_vision_dim": "#0E7490",
    "accent_voice": "#A78BFA",        # Violet for Voice Commands
    "accent_voice_dim": "#6D28D9",
    "accent_fusion": "#34D399",       # Emerald for Multimodal Fusion / Active
    "accent_warning": "#FBBF24",      # Amber for Paused
    "accent_danger": "#FB7185",       # Rose for Stop / Error
}


def build_stylesheet() -> str:
    c = COLORS
    return f"""
    QWidget {{
        background-color: {c["bg_root"]};
        color: {c["text_primary"]};
        font-family: "Segoe UI", "Inter", "Arial", sans-serif;
        font-size: 13px;
    }}

    QMainWindow {{
        background-color: {c["bg_root"]};
    }}

    /* Sidebar */
    QFrame#Sidebar {{
        background-color: {c["bg_sidebar"]};
        border-right: 1px solid {c["border_subtle"]};
    }}

    QPushButton#NavButton {{
        background-color: transparent;
        color: {c["text_secondary"]};
        text-align: left;
        padding: 11px 16px;
        border-radius: 10px;
        border: 1px solid transparent;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton#NavButton:hover {{
        background-color: {c["bg_card"]};
        color: {c["text_primary"]};
    }}
    QPushButton#NavButton[active="true"] {{
        background-color: #16263F;
        color: {c["accent_vision"]};
        border: 1px solid #1E3A5F;
        font-weight: 600;
    }}

    /* Header Bar */
    QFrame#TopBar {{
        background-color: {c["bg_sidebar"]};
        border-bottom: 1px solid {c["border_subtle"]};
    }}

    /* Cards & Panels */
    QFrame#Card {{
        background-color: {c["bg_surface"]};
        border: 1px solid {c["border"]};
        border-radius: 14px;
    }}
    QFrame#SubCard {{
        background-color: {c["bg_card"]};
        border: 1px solid {c["border_subtle"]};
        border-radius: 10px;
    }}

    QLabel {{
        background-color: transparent;
    }}
    QLabel#PageTitle {{
        font-size: 20px;
        font-weight: 700;
        color: {c["text_primary"]};
    }}
    QLabel#SectionTitle {{
        font-size: 14px;
        font-weight: 600;
        color: {c["text_primary"]};
    }}
    QLabel#MutedLabel {{
        color: {c["text_secondary"]};
        font-size: 12px;
    }}

    /* Status Pills */
    QLabel#StatusPill {{
        padding: 4px 10px;
        border-radius: 11px;
        font-size: 11px;
        font-weight: 600;
    }}

    /* Buttons */
    QPushButton {{
        background-color: {c["bg_card"]};
        color: {c["text_primary"]};
        border: 1px solid {c["border"]};
        border-radius: 9px;
        padding: 8px 14px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {c["bg_card_hover"]};
        border-color: #33486B;
    }}
    QPushButton:pressed {{
        background-color: #0F172A;
    }}
    QPushButton:disabled {{
        color: {c["text_muted"]};
        background-color: {c["bg_input"]};
        border-color: {c["border_subtle"]};
    }}

    QPushButton#PrimaryButton {{
        background-color: #0891B2;
        color: #FFFFFF;
        border: 1px solid #22D3EE;
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: #06B6D4;
    }}

    QPushButton#VoiceButton {{
        background-color: #5B21B6;
        color: #FFFFFF;
        border: 1px solid #A78BFA;
        font-weight: 600;
    }}
    QPushButton#VoiceButton:hover {{
        background-color: #6D28D9;
    }}

    QPushButton#FusionButton {{
        background-color: #065F46;
        color: #ECFDF5;
        border: 1px solid #34D399;
        font-weight: 600;
    }}
    QPushButton#FusionButton:hover {{
        background-color: #047857;
    }}

    QPushButton#DangerButton {{
        background-color: #4C1D2D;
        color: #FFE4E6;
        border: 1px solid #FB7185;
        font-weight: 600;
    }}
    QPushButton#DangerButton:hover {{
        background-color: #881337;
    }}

    QPushButton#SimGestureBtn {{
        background-color: #102436;
        color: #CFFAFE;
        border: 1px solid #164E63;
        border-radius: 10px;
        padding: 9px 12px;
        text-align: left;
        font-weight: 500;
    }}
    QPushButton#SimGestureBtn:hover {{
        background-color: #16364F;
        border-color: {c["accent_vision"]};
    }}

    QPushButton#SimVoiceBtn {{
        background-color: #1F1838;
        color: #EDE9FE;
        border: 1px solid #4C1D95;
        border-radius: 10px;
        padding: 9px 12px;
        text-align: left;
        font-weight: 500;
    }}
    QPushButton#SimVoiceBtn:hover {{
        background-color: #2E2154;
        border-color: {c["accent_voice"]};
    }}

    /* Inputs */
    QLineEdit, QComboBox, QSpinBox {{
        background-color: {c["bg_input"]};
        color: {c["text_primary"]};
        border: 1px solid {c["border"]};
        border-radius: 8px;
        padding: 7px 10px;
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
        border: 1px solid {c["accent_vision"]};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c["bg_card"]};
        color: {c["text_primary"]};
        selection-background-color: #1E3A5F;
        border: 1px solid {c["border"]};
    }}

    /* Sliders */
    QSlider::groove:horizontal {{
        height: 6px;
        background: {c["bg_input"]};
        border: 1px solid {c["border"]};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: {c["accent_vision"]};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: #FFFFFF;
        border: 2px solid {c["accent_vision"]};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 8px;
    }}

    /* Checkboxes */
    QCheckBox {{
        spacing: 8px;
        background-color: transparent;
    }}
    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 5px;
        border: 1px solid {c["border"]};
        background-color: {c["bg_input"]};
    }}
    QCheckBox::indicator:checked {{
        background-color: {c["accent_vision"]};
        border-color: {c["accent_vision"]};
    }}

    /* Tables */
    QTableWidget {{
        background-color: {c["bg_surface"]};
        alternate-background-color: {c["bg_card"]};
        gridline-color: {c["border_subtle"]};
        border: 1px solid {c["border"]};
        border-radius: 10px;
        selection-background-color: #1C314F;
    }}
    QHeaderView::section {{
        background-color: {c["bg_sidebar"]};
        color: {c["text_secondary"]};
        padding: 9px 10px;
        border: none;
        border-bottom: 1px solid {c["border"]};
        font-weight: 600;
        font-size: 12px;
    }}

    /* Scrollbars */
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: #2B3B59;
        min-height: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: #3B527A;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: #2B3B59;
        min-width: 28px;
        border-radius: 4px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
    }}
    """
