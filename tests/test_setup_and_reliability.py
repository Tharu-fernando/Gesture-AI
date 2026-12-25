"""Automated tests for GestureVoice setup, launcher, logging, single-instance, DPI, and first-run checks."""

from __future__ import annotations

import ast
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication

import main as gv_main
from gesturevoice.services.app_runtime import (
    SingleInstanceGuard,
    format_readiness_issues,
    run_first_run_checks,
    setup_rotating_logging,
)

_APP = QApplication.instance() or QApplication([])


class TestSetupAndReliability(unittest.TestCase):
    """Covers requirements, lock file, launcher recovery, rotating logs, single-instance, DPI & first-run."""

    def test_01_requirements_bounded_no_unused_and_lock_file_valid(self) -> None:
        req_lines = [
            ln.strip()
            for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertGreaterEqual(len(req_lines), 10)
        names_lower = set()
        for ln in req_lines:
            self.assertIn(">=", ln, f"Missing lower bound: {ln}")
            self.assertIn("<", ln, f"Missing upper bound: {ln}")
            pkg = ln.split(">=")[0].strip().lower()
            names_lower.add(pkg)

        self.assertNotIn("pynput", names_lower, "Unused package pynput must be removed")
        for must_have in ("pyside6-essentials", "opencv-python", "mediapipe", "vosk", "certifi", "pyperclip"):
            self.assertIn(must_have, names_lower)

        # Lock file must exist and pin every package with ==
        lock_path = ROOT / "requirements.lock.txt"
        self.assertTrue(lock_path.is_file(), "requirements.lock.txt missing")
        lock_lines = [
            ln.strip()
            for ln in lock_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertGreaterEqual(len(lock_lines), 12)
        for ln in lock_lines:
            self.assertIn("==", ln, f"Lock file entry must be exact pinned: {ln}")
            self.assertFalse(ln.lower().startswith("pynput=="))

        # Every direct 3rd-party import in main.py + gesturevoice/ must map to requirements.txt
        import_to_pkg = {
            "pil": "pillow",
            "pyside6": "pyside6-essentials",
            "cv2": "opencv-python",
            "anthropic": "anthropic",
            "certifi": "certifi",
            "mediapipe": "mediapipe",
            "numpy": "numpy",
            "pyautogui": "pyautogui",
            "pyperclip": "pyperclip",
            "sounddevice": "sounddevice",
            "truststore": "truststore",
            "vosk": "vosk",
        }
        stdlib = sys.stdlib_module_names
        found: set[str] = set()
        for p in [ROOT / "main.py", *sorted((ROOT / "gesturevoice").rglob("*.py"))]:
            tree = ast.parse(p.read_text(encoding="utf-8-sig"))
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    for a in n.names:
                        found.add(a.name.split(".")[0])
                elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                    found.add(n.module.split(".")[0])
        third_party = {m for m in found if m not in stdlib and m != "gesturevoice"}
        for mod in third_party:
            pkg = import_to_pkg.get(mod.lower(), mod.lower())
            self.assertIn(pkg, names_lower, f"Imported module '{mod}' (package '{pkg}') missing from requirements.txt")

    def test_02_rotating_logs_redact_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = setup_rotating_logging(Path(td))
            test_logger = logging.getLogger("gesturevoice.test.privacy")
            test_logger.warning("Test error with leaked key sk-ant-api03-1234567890abcdef and normal info")
            for h in logging.getLogger().handlers:
                h.flush()
            text = log_path.read_text(encoding="utf-8")
            self.assertIn("[REDACTED]", text)
            self.assertNotIn("sk-ant-api03-1234567890abcdef", text)
            self.assertIn("normal info", text)
            # Clean up temporary handler so TemporaryDirectory can delete cleanly on Windows
            root_l = logging.getLogger()
            for h in list(root_l.handlers):
                if getattr(h, "baseFilename", "") == str(log_path.resolve()):
                    root_l.removeHandler(h)
                    h.close()

    def test_03_single_instance_guard_raises_existing_window(self) -> None:
        srv_name = f"GestureVoice-TestSingle-{os.getpid()}"
        g1 = SingleInstanceGuard(srv_name)
        g2 = SingleInstanceGuard(srv_name)
        raised = []
        g1.second_instance_requested.connect(lambda: raised.append(True))
        try:
            self.assertTrue(g1.acquire_or_notify_existing())
            self.assertFalse(g2.acquire_or_notify_existing())
            for _ in range(10):
                _APP.processEvents()
            self.assertTrue(len(raised) >= 1, "First instance did not receive raise signal from second launch")
        finally:
            g2.release()
            g1.release()

    def test_04_first_run_checks_missing_camera_mic_and_models(self) -> None:
        # All healthy
        ok_items = run_first_run_checks(probe_camera_fn=lambda _i: True, probe_mic_fn=lambda: True)
        self.assertEqual(format_readiness_issues(ok_items), "")

        # Missing camera + missing mic + empty assets folder (missing hand & voice models)
        with tempfile.TemporaryDirectory() as td:
            bad_items = run_first_run_checks(
                assets_dir=Path(td),
                camera_index=0,
                probe_camera_fn=lambda _i: False,
                probe_mic_fn=lambda: False,
            )
            by_name = {it.name: it for it in bad_items}
            for k in ("Hand Model", "Offline Voice Model", "Camera", "Microphone"):
                self.assertFalse(by_name[k].ok, f"Expected {k} to fail")
                self.assertTrue(len(by_name[k].fix_hint) > 15, f"Missing fix hint for {k}")
            msg = format_readiness_issues(bad_items)
            self.assertIn("How to fix:", msg)

    def test_05_windows_background_throttling_and_per_monitor_dpi(self) -> None:
        # Live Win11 call succeeds with proper argtypes/restype
        self.assertTrue(gv_main._disable_windows_background_throttling())

        # Subprocess proves Per-Monitor V2 DPI (2) is set BEFORE QApplication and NOT downgraded to System (1)
        code = (
            "import ctypes, sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
            "import main as m; m._enable_per_monitor_v2_dpi(); "
            "import gesturevoice.state; "
            "lvl = ctypes.c_int(0); ctypes.windll.shcore.GetProcessDpiAwareness(0, ctypes.byref(lvl)); "
            "print('DPI_LEVEL=' + str(lvl.value))"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        self.assertIn("DPI_LEVEL=2", out, f"Expected Per-Monitor V2 DPI (2), got: {out}")

    def test_06_launcher_bat_failed_install_and_half_finished_venv_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            bat = work / "run_gesturevoice.bat"
            bat_bytes = (ROOT / "run_gesturevoice.bat").read_bytes()
            bat.write_bytes(bat_bytes)
            env_fail = dict(os.environ, GESTUREVOICE_NO_PAUSE="1", PIP_NO_INDEX="1")
            env_ok = dict(os.environ, GESTUREVOICE_NO_PAUSE="1")

            # A. Failed install (nonexistent package) -> must exit non-zero and NEVER leave stamp file
            (work / "requirements.txt").write_text("nonexistent-gesturevoice-pkg-xyz==99.99.99\n", encoding="utf-8")
            proc = subprocess.run(
                ["cmd.exe", "/c", str(bat), "--check-only"],
                cwd=str(work),
                env=env_fail,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertNotEqual(proc.returncode, 0, f"Failed install should exit non-zero: {proc.stdout}")
            self.assertIn("ERROR", proc.stdout + proc.stderr)
            self.assertFalse((work / ".venv" / ".gv_deps_stamp").exists())

            # B. Half-finished .venv (no stamp) with lightweight valid requirements -> detects & recovers!
            bat_fast = bat_bytes.replace(
                b"import PySide6, cv2, mediapipe, vosk, sounddevice, numpy, PIL",
                b"import sys",
            )
            bat.write_bytes(bat_fast)
            (work / "requirements.txt").write_text("# empty test req\n", encoding="utf-8")
            proc2 = subprocess.run(
                ["cmd.exe", "/c", str(bat), "--check-only"],
                cwd=str(work),
                env=env_ok,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc2.returncode, 0, f"Half-finished .venv recovery failed:\n{proc2.stdout}\n{proc2.stderr}")
            stamp = work / ".venv" / ".gv_deps_stamp"
            self.assertTrue(stamp.is_file(), "Expected dependency stamp after successful install")
            hash1 = stamp.read_text(encoding="utf-8").strip()

            # C. Old .venv with changed requirements.txt -> detects hash change and re-runs install!
            (work / "requirements.txt").write_text("# changed requirement comment\n", encoding="utf-8")
            proc3 = subprocess.run(
                ["cmd.exe", "/c", str(bat), "--check-only"],
                cwd=str(work),
                env=env_ok,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc3.returncode, 0, f"Changed requirements reinstall failed:\n{proc3.stdout}\n{proc3.stderr}")
            self.assertIn("Installing / updating dependencies", proc3.stdout)
            hash2 = stamp.read_text(encoding="utf-8").strip()
            self.assertNotEqual(hash1, hash2)

    def test_07_gitignore_protects_secrets_and_preserves_models(self) -> None:
        gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pat in (".env", "*.log", "logs/", "*.wav", "recordings/", "build/", "dist/", "!gesturevoice/assets/**"):
            self.assertIn(pat, gi, f"Missing .gitignore rule: {pat}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
