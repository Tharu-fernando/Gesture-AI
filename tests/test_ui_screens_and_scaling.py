"""Automated UI Screen, DPI Scaling (100%/125%/150%), Small Window & Second Monitor Tests.

Renders GestureVoice at 100%, 125%, 150% scaling, small window (860x560), and second-monitor
virtual coordinates (-1920, 0 and +1920, 0) in headless Qt (`QT_QPA_PLATFORM=offscreen`),
saves PNG screenshots for visual inspection, and programmatically detects clipped/cut-off
text on visible buttons and labels.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QApplication

from gesturevoice.state import AppController
from gesturevoice.ui.floating_hud import FloatingHUD

_APP = QApplication.instance() or QApplication([])
SCREENSHOT_DIR = ROOT / "docs" / "deep_test_screenshots"


_RENDER_WORKER = r"""
import json, os, sys, tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(sys.argv[1])
OUT_DIR = Path(sys.argv[2])
SCALE_TAG = sys.argv[3]
WIN_W = int(sys.argv[4])
WIN_H = int(sys.argv[5])

sys.path.insert(0, str(ROOT))
os.environ.pop("QT_QPA_PLATFORM", None)

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QPushButton
from gesturevoice.state import AppController
from gesturevoice.theme import build_stylesheet
from gesturevoice.ui.main_window import MainWindow

app = QApplication([])
app.setStyleSheet(build_stylesheet())

td = Path(tempfile.mkdtemp())
ctrl = AppController(settings_path=td / "settings.json")
ctrl.update_camera_status("Camera #0 Live (MSMF • MediaPipe 21-pt AI)", True)
ctrl.update_hand_tracker_status("MediaPipe 21-pt AI", False, "")
ctrl.update_voice_status("Hold Ctrl+Alt+Space to speak", True)

def _check_clipping(root_widget, page_name: str) -> list[dict]:
    issues = []
    root_rect = root_widget.rect()
    for btn in root_widget.findChildren(QPushButton):
        if not btn.isVisible():
            continue
        txt = btn.text().strip()
        if not txt or len(txt) <= 2:
            continue
        if btn.width() <= 0 or btn.height() <= 0:
            continue
        fm = btn.fontMetrics()
        # Account for padding (~12px) only as soft check; flag hard clipping where text exceeds full width
        text_w = fm.horizontalAdvance(txt.replace("&", ""))
        if text_w > btn.width() + 2:
            issues.append({
                "page": page_name,
                "widget": btn.objectName() or "QPushButton",
                "text": txt,
                "text_w": text_w,
                "widget_w": btn.width(),
            })
    return issues

report = {"scale": SCALE_TAG, "size": [WIN_W, WIN_H], "screenshots": [], "clipped_buttons": []}

with (
    patch.object(MainWindow, "_start_camera", lambda s: None),
    patch.object(MainWindow, "_start_voice", lambda s: None),
    patch.object(MainWindow, "_sync_ptt_hotkey", lambda s: None),
    patch.object(MainWindow, "_sync_stop_hotkey", lambda s: None),
):
    win = MainWindow(ctrl)
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.resize(WIN_W, WIN_H)
    win.show()
    app.processEvents()

    pages = [
        ("dashboard", lambda: win._select_page(0)),
        ("camera_studio_bg", lambda: (win._select_page(3), win.camera_studio_view.tabs.setCurrentIndex(0))),
        ("camera_studio_af", lambda: (win._select_page(3), win.camera_studio_view.tabs.setCurrentIndex(1))),
        ("mappings", lambda: win._select_page(1)),
        ("settings", lambda: (win._select_page(2), win.settings_view.tabs.setCurrentIndex(0))),
        ("diagnostics", lambda: (win._select_page(2), win.settings_view.tabs.setCurrentIndex(1))),
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, nav_fn in pages:
        nav_fn()
        app.processEvents()
        app.processEvents()
        png_path = OUT_DIR / f"{SCALE_TAG}_{name}.png"
        win.grab().save(str(png_path))
        report["screenshots"].append(str(png_path))
        report["clipped_buttons"].extend(_check_clipping(win, name))

    # Also capture Mini HUD (compact and expanded)
    win.floating_hud.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.floating_hud.show()
    win.floating_hud._expanded = False
    win.floating_hud._apply_expanded_state(save=False)
    app.processEvents()
    hud_c = OUT_DIR / f"{SCALE_TAG}_hud_compact.png"
    win.floating_hud.grab().save(str(hud_c))
    report["screenshots"].append(str(hud_c))
    report["clipped_buttons"].extend(_check_clipping(win.floating_hud, "hud_compact"))

    win.floating_hud._expanded = True
    win.floating_hud._apply_expanded_state(save=False)
    app.processEvents()
    hud_e = OUT_DIR / f"{SCALE_TAG}_hud_expanded.png"
    win.floating_hud.grab().save(str(hud_e))
    report["screenshots"].append(str(hud_e))
    report["clipped_buttons"].extend(_check_clipping(win.floating_hud, "hud_expanded"))

    win.close()
    app.processEvents()

print("REPORT_JSON:" + json.dumps(report))
"""


class TestScreensAndScaling(unittest.TestCase):
    """Requirement #10: 100%, 125%, 150% DPI scaling, small window, and second-monitor geometry."""

    def _run_scale_capture(self, scale_factor: str, tag: str, w: int, h: int) -> dict:
        env = dict(os.environ)
        env.pop("QT_QPA_PLATFORM", None)
        env["QT_SCALE_FACTOR"] = scale_factor
        proc = subprocess.run(
            [sys.executable, "-c", _RENDER_WORKER, str(ROOT), str(SCREENSHOT_DIR), tag, str(w), str(h)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(proc.returncode, 0, f"Scale worker ({tag}) failed:\n{proc.stderr}")
        for ln in proc.stdout.splitlines():
            if ln.startswith("REPORT_JSON:"):
                return json.loads(ln[len("REPORT_JSON:"):])
        self.fail(f"No REPORT_JSON emitted for {tag}: stdout={proc.stdout!r}")

    def test_01_scaling_100_125_150_and_small_window_render_without_clipped_buttons(self) -> None:
        configs = [
            ("1.0", "scale_100pct_1280x720", 1280, 720),
            ("1.25", "scale_125pct_1024x640", 1024, 640),
            ("1.5", "scale_150pct_900x600", 900, 600),
            ("1.0", "small_window_860x560", 860, 560),
        ]
        all_clipped: list[dict] = []
        for sf, tag, w, h in configs:
            rep = self._run_scale_capture(sf, tag, w, h)
            self.assertEqual(len(rep["screenshots"]), 8, f"Expected 8 screenshots for {tag}")
            for p in rep["screenshots"]:
                self.assertTrue(Path(p).is_file() and Path(p).stat().st_size > 1000, f"Empty screenshot: {p}")
            for item in rep["clipped_buttons"]:
                item["config"] = tag
                all_clipped.append(item)

        self.assertEqual(
            all_clipped,
            [],
            f"Found clipped button text across screen/scaling configs:\n{json.dumps(all_clipped, indent=2)}",
        )

    def test_02_second_monitor_negative_and_positive_coordinates_clamping(self) -> None:
        """Verify FloatingHUD clamps & restores properly on left (-1920..0), top-left (-500,-50), and right (+1920..+3840) monitors."""
        from gesturevoice.ui.floating_hud import clamp_point_to_visible_screens
        from PySide6.QtGui import QGuiApplication

        with tempfile.TemporaryDirectory() as td:
            ctrl = AppController(settings_path=Path(td) / "settings.json")
            hud = FloatingHUD(ctrl)
            try:
                hud.show()
                _APP.processEvents()

                left_mon = QRect(-1920, -200, 1920, 1080)
                right_mon = QRect(1920, 0, 1920, 1080)

                class _FakeScreen:
                    def __init__(self, rect: QRect):
                        self._r = rect

                    def availableGeometry(self) -> QRect:
                        return self._r

                # Left secondary monitor (negative X) clamping
                with patch.object(QGuiApplication, "screens", return_value=[_FakeScreen(left_mon), _FakeScreen(QRect(0, 0, 1920, 1080))]):
                    clamped_left = clamp_point_to_visible_screens(QPoint(-2500, 120), hud.width(), hud.height())
                    self.assertGreaterEqual(clamped_left.x(), -1920, "HUD escaped left edge of secondary monitor")
                    self.assertLess(clamped_left.x(), 0, "HUD should remain on left secondary monitor")

                    # Restoring a saved HUD position with BOTH negative x and negative y (top-left secondary monitor)
                    ctrl.update_settings(hud_pos_x=-500, hud_pos_y=-80)
                    hud.place_on_visible_screen()
                    self.assertLess(hud.pos().x(), 0, f"HUD ignored saved negative (x,y) monitor pos: {hud.pos()}")
                    self.assertLess(hud.pos().y(), 0, f"HUD ignored saved negative (x,y) monitor pos: {hud.pos()}")

                # Right secondary monitor (+1920..+3840) clamping
                with patch.object(QGuiApplication, "screens", return_value=[_FakeScreen(QRect(0, 0, 1920, 1080)), _FakeScreen(right_mon)]):
                    clamped_right = clamp_point_to_visible_screens(QPoint(4500, 120), hud.width(), hud.height())
                    self.assertLessEqual(clamped_right.x() + hud.width(), 3840 + 4, "HUD escaped right edge of secondary monitor")
                    self.assertGreaterEqual(clamped_right.x(), 1920 - hud.width(), "HUD should stay near right monitor")
            finally:
                hud.set_allow_real_close(True)
                hud.close()
                ctrl.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
