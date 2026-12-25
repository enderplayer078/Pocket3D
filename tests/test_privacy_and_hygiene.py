"""Privacy, external-SSD storage hygiene, and git tracking invariants for Pocket3D v10."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from tests._common import PRIVATE_HOME_PREFIX, ROOT

FORBIDDEN_STRINGS = (
    PRIVATE_HOME_PREFIX,
    "Obsidian" + " Vault",
    "90_" + "Private",
    "ghp" + "_",
    "AIza" + "Sy",
)


def _git_ls_files(*args: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                pass
    return total


class TestPrivacyAndHygiene(unittest.TestCase):
    """Ensure zero private leaks, tiny internal SSD caches, and no tracked lab notebooks."""

    def test_pre_publish_audit_passes(self) -> None:
        audit_script = ROOT / "src" / "eval" / "pre_publish_audit.py"
        self.assertTrue(audit_script.is_file(), "Missing src/eval/pre_publish_audit.py")
        proc = subprocess.run(
            [sys.executable, str(audit_script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"pre_publish_audit.py failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}",
        )
        self.assertIn("PASS:", proc.stdout)

    def test_internal_ssd_hf_cache_stays_tiny(self) -> None:
        # Hard rule: weights/caches live on /Volumes/A/AI Workshop II/cache/hf, NEVER internal SSD.
        hf_home_default = Path.home() / ".cache" / "huggingface"
        size_bytes = _dir_size_bytes(hf_home_default)
        max_bytes = 50 * 1024 * 1024  # 50 MiB hard ceiling (baseline is ~36 KiB)
        self.assertLess(
            size_bytes,
            max_bytes,
            f"Internal SSD ~/.cache/huggingface grew to {size_bytes / (1024*1024):.1f} MiB! "
            f"Ensure HF_HOME='/Volumes/A/AI Workshop II/cache/hf' is exported everywhere.",
        )

    def test_no_lab_notebooks_or_private_files_tracked(self) -> None:
        tracked = _git_ls_files()
        bad_patterns = (
            re.compile(r"^labs/.*\.ipynb$", re.I),
            re.compile(r"STUDENT.*\.ipynb$", re.I),
            re.compile(r"(^|/)GEMINI\.md$", re.I),
            re.compile(r"(^|/)HANDOVER_GUIDE\.md$", re.I),
            re.compile(r"90_" + r"Private"),
            re.compile(r"(^|/)\.env(\.|$)"),
        )
        violations = [f for f in tracked if any(p.search(f) for p in bad_patterns)]
        self.assertEqual(violations, [], f"Forbidden files tracked by git: {violations}")

    def test_no_private_strings_in_tracked_public_files(self) -> None:
        tracked = _git_ls_files()
        text_exts = {".md", ".html", ".js", ".css", ".json", ".py", ".yml", ".yaml", ".txt", ".sh"}
        leaks: list[str] = []
        for rel in tracked:
            if rel == "src/eval/pre_publish_audit.py":
                continue
            fp = ROOT / rel
            if not fp.is_file() or fp.suffix.lower() not in text_exts:
                continue
            if fp.stat().st_size > 5 * 1024 * 1024:
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for needle in FORBIDDEN_STRINGS:
                if needle in txt:
                    leaks.append(f"{rel} contains {needle!r}")
        self.assertEqual(leaks, [], f"Private string leaks in tracked files: {leaks}")

    def test_gpu_lock_script_exists_and_executable(self) -> None:
        lock_script = ROOT / "scripts" / "with_gpu_lock.sh"
        self.assertTrue(lock_script.is_file(), "Missing scripts/with_gpu_lock.sh")
        self.assertTrue(os.access(lock_script, os.X_OK), "scripts/with_gpu_lock.sh is not executable")


if __name__ == "__main__":
    unittest.main()
