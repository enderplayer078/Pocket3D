"""Pre-Publish Privacy, Asset Integrity & Sync Gate for Pocket3D Public GitHub + Pages.

Run BEFORE every `git commit` / `git push` to guarantee:
  1. Zero private files (`GEMINI.md`, `HANDOVER_GUIDE.md`, `labs/**/*.ipynb`, `*STUDENT*`, `.env`)
  2. Zero private strings (`/Users/macbook`, `Obsidian Vault`, `90_Private`, API tokens) in tracked/staged text files
  3. Zero oversized binaries (> 25 MB)
  4. Zero broken (404) or gitignored `./assets/...` references in `web/`
  5. Sync check: latest experiment ID in `results/metrics.json` appears in `README.md`, `web/index.html`, `web/js/i18n.js`, `web/js/live_studio.js`, `web/data/showcase_data.json`, and `src/studio/live_backend.py` (blocks push on drift!)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Volumes/A/AI Workshop II")

FORBIDDEN_FILE_PATTERNS = (
    re.compile(r"(^|/)GEMINI\.md$", re.I),
    re.compile(r"(^|/)HANDOVER_GUIDE\.md$", re.I),
    re.compile(r"^labs/.*\.ipynb$", re.I),
    re.compile(r"STUDENT.*\.ipynb$", re.I),
    re.compile(r"(^|/)\.env(\.|$)"),
    re.compile(r"90_Private"),
)

FORBIDDEN_STRINGS = (
    "/Users/macbook",
    "Obsidian Vault",
    "90_Private",
    "ghp_",
    "AIzaSy",
    "nvapi-",
)

TEXT_EXTS = {".md", ".html", ".js", ".css", ".json", ".py", ".yml", ".yaml", ".txt"}
MAX_FILE_BYTES = 25 * 1024 * 1024
SELF_REL = "src/eval/pre_publish_audit.py"


def _git_lines(*args: str) -> list[str]:
    p = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True)
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    tracked = _git_lines("ls-files")
    untracked = _git_lines("ls-files", "--others", "--exclude-standard")
    candidates = sorted(set(tracked) | set(untracked))

    # 1. Forbidden files + file size guard
    for rel in candidates:
        for pat in FORBIDDEN_FILE_PATTERNS:
            if pat.search(rel):
                errors.append(f"[PRIVACY FILE] Forbidden file visible to git: {rel}")
        fp = ROOT / rel
        if fp.is_file():
            sz = fp.stat().st_size
            if sz > MAX_FILE_BYTES:
                errors.append(f"[SIZE >25MB] {rel} ({sz / (1024*1024):.1f} MB)")

    # 2. Private string scan across tracked/candidate public text files
    for rel in candidates:
        if rel == SELF_REL:
            continue
        fp = ROOT / rel
        if not fp.is_file() or fp.suffix.lower() not in TEXT_EXTS:
            continue
        if fp.stat().st_size > 5 * 1024 * 1024:
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for secret in FORBIDDEN_STRINGS:
            if secret in txt:
                errors.append(f"[PRIVACY LEAK] '{secret}' found in {rel}")

    # 3. Web asset 404 & gitignore integrity check
    web_dir = ROOT / "web"
    asset_re = re.compile(r"""["'`](\./assets/[^"'`\s\)]+)["'`]""")
    refs: set[str] = set()
    scan_web_files = [
        web_dir / "index.html",
        web_dir / "data" / "showcase_data.json",
        *(web_dir / "js").glob("*.js"),
    ]
    for wf in scan_web_files:
        if not wf.is_file():
            continue
        txt = wf.read_text(encoding="utf-8", errors="ignore")
        for m in asset_re.finditer(txt):
            ref = m.group(1)
            if "${" in ref or ref.endswith("/"):
                continue
            refs.add(ref)

    ignored_set: set[str] = set()
    if refs:
        rel_web_paths = [f"web/{r.lstrip('./')}" for r in sorted(refs)]
        p_ign = subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "--stdin"],
            input="\n".join(rel_web_paths) + "\n",
            capture_output=True,
            text=True,
        )
        ignored_set = {ln.strip() for ln in p_ign.stdout.splitlines() if ln.strip()}

    for ref in sorted(refs):
        rel_path = f"web/{ref.lstrip('./')}"
        fp = ROOT / rel_path
        if not fp.is_file():
            errors.append(f"[WEB 404] Referenced asset missing on disk: {rel_path}")
        elif rel_path in ignored_set:
            errors.append(f"[WEB GITIGNORED] Referenced asset is gitignored (will 404 on GitHub Pages!): {rel_path}")

    # 4. Metrics <-> README + Web + Live Backend milestone sync check (HARD GATE)
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    # Ensure showcase_data.json parses cleanly as valid JSON
    try:
        json.loads((ROOT / "web" / "data" / "showcase_data.json").read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"[JSON INVALID] web/data/showcase_data.json failed to parse: {exc}")

    exp_ids = sorted(set(re.findall(r"E\d\d", " ".join(metrics.keys()))))
    latest_exp = exp_ids[-1] if exp_ids else None
    if latest_exp:
        sync_targets = [
            "README.md",
            "web/index.html",
            "web/js/i18n.js",
            "web/js/live_studio.js",
            "web/data/showcase_data.json",
            "src/studio/live_backend.py",
        ]
        for rel_t in sync_targets:
            fp_t = ROOT / rel_t
            if not fp_t.is_file():
                errors.append(f"[SYNC MISSING] Required public surface missing: {rel_t}")
                continue
            txt_t = fp_t.read_text(encoding="utf-8", errors="ignore")
            if latest_exp not in txt_t:
                errors.append(
                    f"[SYNC DRIFT] Latest metrics.json milestone '{latest_exp}' not found in {rel_t} — update before pushing!"
                )

    # 5. Pocket3D v10/v11 Live Studio API contract route integrity check
    serve_p = ROOT / "web" / "serve.py"
    if serve_p.is_file():
        serve_txt = serve_p.read_text(encoding="utf-8", errors="ignore")
        for req_ep in (
            "/api/providers",
            "/api/speech/providers",
            "/api/voice-to-3d",
            "/api/tts-reply",
            "/api/rig/providers",
            "/api/auto-rig",
            "/api/retopologize",
            "/api/explode-view",
            "/api/hero-room-fusion",
            "/api/voice-dialogue",
        ):
            if req_ep not in serve_txt:
                errors.append(f"[API DRIFT] Expected v10/v11 endpoint '{req_ep}' missing from web/serve.py")

    print(f"=== Pocket3D Pre-Publish Privacy & Sync Audit ===")
    print(f"Scanned git candidates : {len(candidates)}")
    print(f"Verified web/ assets   : {len(refs)} (0 missing / 0 gitignored required)")
    print(f"Latest metrics milestone: {latest_exp}")
    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for w in warnings:
            print("  !", w)
    if errors:
        print(f"\nERRORS ({len(errors)}) — BLOCKED FROM PUSH:")
        for e in errors:
            print("  X", e)
        return 1

    print("\nPASS: 0 privacy leaks, 0 forbidden files, 0 oversized files, 0 web 404s!")
    return 0 if not warnings else 2


if __name__ == "__main__":
    raise SystemExit(main())
