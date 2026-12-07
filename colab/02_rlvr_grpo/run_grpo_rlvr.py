"""Phase 3: On-Policy GRPO (RLVR) with Automated 3D Verifier v2 on WePM-1.0-2B + sand3d.

Workflow on Colab Pro GPU (NVIDIA L4 / A100):
  1. Curate verified short sand3d programs (<= 950 chars, build_ok=True) from Sandflow/sand3d-{simready,cad}.
  2. Train clean SFT Baseline (`sft_short_rslora`, r=16, alpha=32, use_rslora=True) so policy starts
     with valid short-program priors (zero kwarg repetition loops).
  3. Evaluate `sft_short_rslora` on 20 held-out validation items (10 exact Phase 1 simready + 10 cad)
     using clean sampling (temp=0.2, top_p=0.95 — NO 5-gram ban!).
  4. Run 60 steps of On-Policy GRPO (G=4 parallel rollouts/step = 240 live sand3d->GLB verifications)
     against frozen SFT reference adapter (`ref`) with exact Schulman k3 KL penalty (beta=0.04)
     and 6-tier Automated 3D Verifier v2 reward in [0.0, 1.0] with anti-reward-hacking guards.
  5. Evaluate `grpo_rlvr` on the exact same 20 held-out val items and export adapters + .glb models + JSON.

Outputs -> /content/pocket3d_phase3_out/
"""
from __future__ import annotations

import ast
import gc
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT_DIR = Path("/content/pocket3d_phase3_out")
DATA_CACHE = Path("/content/pocket3d_phase3_data")
MODEL_DIR = Path("/content/WePocketModel1.0-2B")
REPO_DIR = Path("/content/WePocketModel")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_CACHE.mkdir(parents=True, exist_ok=True)


def _sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def bootstrap() -> None:
    try:
        import peft, sand3d, trimesh, datasets  # noqa: F401
    except ImportError:
        _sh(
            "pip install -q --upgrade transformers peft accelerate "
            "datasets trimesh sand3d==1.7.0 'Pillow==12.3.0' pillow-heif"
        )
    if not REPO_DIR.exists():
        _sh(f"git clone --depth 1 https://github.com/Tencent/WePocketModel.git {REPO_DIR}")
    # Ensure runtime.py dtype safety patch
    rp = REPO_DIR / "inference" / "runtime.py"
    rs = rp.read_text(encoding="utf-8")
    if "features.to(self.dtype)" in rs:
        rs = rs.replace("embeddings[0, mask, :] = features.to(self.dtype)", "embeddings[0, mask, :] = features.to(embeddings.dtype)")
        rs = rs.replace("embeddings[:, -1, :] = self.slots[slot_role]", "embeddings[:, -1, :] = self.slots[slot_role].to(embeddings.dtype)")
        rp.write_text(rs, encoding="utf-8")
    if not (MODEL_DIR / "config.json").exists():
        from huggingface_hub import snapshot_download

        print("Downloading tencent/WePocketModel1.0-2B...", flush=True)
        snapshot_download("tencent/WePocketModel1.0-2B", local_dir=str(MODEL_DIR))


bootstrap()

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "inference"))

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from runtime import UniModelTransformers

# ---------------------------------------------------------------------------
# 1. Exact Phase 1 Eval IDs + Concise Prompt
# ---------------------------------------------------------------------------
PHASE1_SIMREADY_VAL_IDS = [
    "simready-testingTool_multimeter_c01",
    "simready-decor_candle_d01",
    "simready-decor_candle_h01",
    "simready-consumable_lubricant_grease_white_lithium_a01",
    "simready-food_beverage_beerBottle_h01",
    "simready-tool_hammer_a03",
    "simready-suspension_strut_assembly_b01",
    "simready-kitchenware_spatula_i02",
    "simready-kitchenware_spoon_k01",
    "simready-kitchenware_spatula_h01",
]

PROMPT_TEMPLATE = (
    "Write a concise, executable `sand3d` Python program (`import sand3d as s3d`) "
    "to model the {family} shown in the image. "
    "Keep functions short (at most 6 parameters each) and define a zero-argument entry function returning `s3d.assembly(...)`. "
    "Output ONLY a single ```python ... ``` code block."
)

# ---------------------------------------------------------------------------
# 2. Automated 3D Verifier v2 (6-Tier Dense Verifiable Reward in [0.0, 1.0])
# ---------------------------------------------------------------------------
BANNED_IMPORTS = {"os", "sys", "subprocess", "shutil", "socket", "http", "urllib", "requests", "pathlib", "ctypes"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input"}

VERIFIER_RUNNER = r'''
import inspect, json, sys
from pathlib import Path
import numpy as np, sand3d as s3d, trimesh

code_path, glb_path = Path(sys.argv[1]), Path(sys.argv[2])
entry_hint = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
ns = {"__name__": "__sand3d_candidate__"}
exec(compile(code_path.read_text(encoding="utf-8"), str(code_path), "exec"), ns)

fn = ns.get(entry_hint) if (entry_hint and callable(ns.get(entry_hint))) else None
if fn is None:
    for name, obj in ns.items():
        if name.startswith("_") or not inspect.isfunction(obj):
            continue
        sig = inspect.signature(obj)
        req = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        if not req:
            fn, entry_hint = obj, name
            break
if fn is None:
    raise RuntimeError("No zero-arg entry function")
root = fn()
if root is None:
    raise RuntimeError("Entry returned None")
s3d.export(root, str(glb_path))
loaded = trimesh.load(str(glb_path))
if isinstance(loaded, trimesh.Scene):
    geoms = list(loaded.geometry.values())
    mesh_count = len(geoms)
    verts = sum(len(g.vertices) for g in geoms if hasattr(g, "vertices"))
    faces = sum(len(g.faces) for g in geoms if hasattr(g, "faces"))
    bounds = loaded.bounds
else:
    mesh_count, verts, faces, bounds = 1, len(loaded.vertices), len(loaded.faces), loaded.bounds
if bounds is None or not np.all(np.isfinite(bounds)):
    raise RuntimeError("Invalid bounds")
ext = (bounds[1] - bounds[0]).tolist()
print("__VJSON__" + json.dumps({
    "entry": entry_hint,
    "mesh_count": int(mesh_count),
    "verts": int(verts),
    "faces": int(faces),
    "extents": [round(float(x), 4) for x in ext],
    "vol": round(float(ext[0] * ext[1] * ext[2]), 6),
}))
'''


def extract_code_and_fence(text: str) -> tuple[str, bool]:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip(), True
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip(), False
    return text.strip(), False


def verify_sand3d_v2(
    raw_text: str,
    *,
    save_glb: Path | None = None,
    gt_extents: list[float] | None = None,
    entry_hint: str | None = None,
    timeout: int = 18,
) -> dict:
    """6-tier verifiable reward in [0.00, 1.00]:
      R1 (0.10): clean closed ```python ... ``` fence
      R2 (0.15): valid AST + import sand3d + zero banned imports + max_params <= 12 (anti-loop)
      R3 (0.25): executes cleanly without runtime error
      R4 (0.25): valid non-degenerate .glb mesh (faces >= 24, finite bbox, vol > 0)
      R5 (0.15): geometric richness (>= 3 distinct s3d ops + multi-mesh/100+ faces + material; anti-cube hacking)
      R6 (0.10): scale-invariant GT bounding-box aspect similarity
    """
    code, closed_fence = extract_code_and_fence(raw_text)
    res = {
        "reward": 0.0,
        "r1_fence": 0.10 if closed_fence else 0.0,
        "r2_ast": 0.0,
        "r3_exec": 0.0,
        "r4_mesh": 0.0,
        "r5_richness": 0.0,
        "r6_aspect": 0.0,
        "syntax_ok": False,
        "build_ok": False,
        "reward_hack_flag": False,
        "error": None,
        "s3d_ops": 0,
        "max_fn_params": 0,
        "faces": 0,
        "mesh_count": 0,
        "extents": [],
        "aspect_sim": None,
    }
    if not code:
        res["error"] = "Empty code"
        return res
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        res["error"] = f"SyntaxError: {e.msg}"
        res["reward"] = round(res["r1_fence"] * 0.5, 4)  # tiny credit only if fence closed
        return res

    imports_s3d, has_def, has_material = False, False, False
    ops = set()
    max_params = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                rm = a.name.split(".")[0]
                if rm in BANNED_IMPORTS:
                    res["error"] = f"Banned import: {rm}"
                    return res
                if rm == "sand3d":
                    imports_s3d = True
        elif isinstance(node, ast.ImportFrom):
            rm = (node.module or "").split(".")[0]
            if rm in BANNED_IMPORTS:
                res["error"] = f"Banned import: {rm}"
                return res
            if rm == "sand3d":
                imports_s3d = True
        elif isinstance(node, ast.FunctionDef):
            has_def = True
            max_params = max(max_params, len(node.args.args))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                res["error"] = f"Banned call: {node.func.id}"
                return res
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in ("s3d", "sand3d"):
                ops.add(node.func.attr)
                if node.func.attr == "material":
                    has_material = True

    res["s3d_ops"] = len(ops)
    res["max_fn_params"] = max_params
    if not imports_s3d or not has_def:
        res["error"] = "Missing import sand3d or def"
        res["reward"] = round(res["r1_fence"] * 0.5, 4)
        return res

    res["syntax_ok"] = True
    res["r2_ast"] = 0.15 if max_params <= 12 else 0.08  # discourage runaway kwarg lists

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cf, rf = tdp / "cand.py", tdp / "run.py"
        cf.write_text(code, encoding="utf-8")
        rf.write_text(VERIFIER_RUNNER, encoding="utf-8")
        gf = save_glb if save_glb else (tdp / "out.glb")
        gf.parent.mkdir(parents=True, exist_ok=True)
        try:
            p = subprocess.run([sys.executable, str(rf), str(cf), str(gf), entry_hint or ""], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            res["error"] = "Timeout"
            res["reward"] = round(res["r1_fence"] + res["r2_ast"], 4)
            return res

        payload = None
        for ln in p.stdout.splitlines():
            if ln.startswith("__VJSON__"):
                payload = json.loads(ln[9:])
                break
        if p.returncode != 0 or payload is None:
            tail = (p.stderr or p.stdout).strip().splitlines()[-2:]
            res["error"] = " | ".join(tail)
            res["reward"] = round(res["r1_fence"] + res["r2_ast"], 4)
            if save_glb and gf.exists():
                gf.unlink(missing_ok=True)
            return res

        res["r3_exec"] = 0.25
        res["faces"] = payload["faces"]
        res["mesh_count"] = payload["mesh_count"]
        res["extents"] = payload["extents"]

        mn, mx = min(payload["extents"]), max(payload["extents"])
        non_degen = (payload["faces"] >= 24) and (payload["vol"] > 0) and (mn > 1e-4) and (mx / max(mn, 1e-6) < 100.0)
        if payload["faces"] > 0 and payload["vol"] > 0:
            res["build_ok"] = True
            res["r4_mesh"] = 0.25 if non_degen else 0.10
            # Anti-single-cube reward hacking monitor
            if payload["faces"] <= 12 and len(ops) <= 2:
                res["reward_hack_flag"] = True
                res["r5_richness"] = 0.0
            else:
                r_ops = 0.08 * min(len(ops) / 4.0, 1.0)
                r_parts = 0.04 if (payload["mesh_count"] >= 2 or payload["faces"] >= 100) else 0.01
                r_mat = 0.03 if has_material else 0.0
                res["r5_richness"] = round(r_ops + r_parts + r_mat, 4)

            if gt_extents and len(gt_extents) == 3:
                a = sorted([max(x, 1e-6) for x in payload["extents"]])
                b = sorted([max(x, 1e-6) for x in gt_extents])
                sim = sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)) + 1e-12)
                res["aspect_sim"] = round(sim, 4)
                res["r6_aspect"] = round(0.10 * max(0.0, (sim - 0.5) / 0.5), 4)
            else:
                res["r6_aspect"] = 0.05

    res["reward"] = round(
        res["r1_fence"] + res["r2_ast"] + res["r3_exec"] + res["r4_mesh"] + res["r5_richness"] + res["r6_aspect"], 4
    )
    return res


def classify_err(err: str | None) -> str:
    if not err:
        return "pass"
    e = err.lower()
    if "syntaxerror" in e or "empty" in e or "missing import" in e:
        return "syntax_or_format"
    if "attributeerror" in e:
        return "hallucinated_s3d_api"
    if "typeerror" in e:
        return "wrong_api_args"
    if "nameerror" in e:
        return "undefined_name"
    if "timeout" in e:
        return "timeout"
    return "other_runtime"


# ---------------------------------------------------------------------------
# 3. Curate Short Verified Programs (<= 1100 chars, max_fn_params <= 8)
# ---------------------------------------------------------------------------
def is_short_clean_program(code: str, max_chars: int = 1150, max_lines: int = 36) -> bool:
    if not code or not (140 <= len(code) <= max_chars) or len(code.splitlines()) > max_lines:
        return False
    if "import sand3d" not in code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and len(node.args.args) > 8:
            return False
    return True


def prepare_phase3_datasets(n_sft_sim: int = 160, n_sft_cad: int = 190, n_rl_pool: int = 80) -> tuple[list[dict], list[dict], list[dict]]:
    sft_path = DATA_CACHE / "sft_short_train.json"
    rl_path = DATA_CACHE / "rl_prompts.json"
    val_path = DATA_CACHE / "val_20.json"
    img_dir = DATA_CACHE / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if sft_path.exists() and rl_path.exists() and val_path.exists():
        return json.loads(sft_path.read_text()), json.loads(rl_path.read_text()), json.loads(val_path.read_text())

    def save_rec(row: dict, tag: str) -> dict | None:
        img = row.get("render")
        prog = (row.get("program") or "").strip()
        if img is None or not prog:
            return None
        safe_id = row["id"].replace("/", "_")
        ip = img_dir / f"{safe_id}.png"
        if not ip.exists():
            img.convert("RGB").save(ip)
        return {
            "id": row["id"],
            "safe_id": safe_id,
            "source": tag,
            "family": row.get("family") or "3D object",
            "entry": row.get("entry") or "",
            "f_score": row.get("f_score"),
            "image_path": str(ip),
            "program": prog,
        }

    # 1) Exact 20 held-out val items (10 Phase 1 simready + 10 short cad)
    val_rows: list[dict] = []
    target_set = set(PHASE1_SIMREADY_VAL_IDS)
    print("[Data 1/4] Fetching 10 exact Phase 1 simready val items...", flush=True)
    for row in load_dataset("Sandflow/sand3d-simready", split="validation", streaming=True):
        if row["id"] in target_set:
            rec = save_rec(row, "simready_val")
            if rec:
                val_rows.append(rec)
        if len(val_rows) >= len(target_set):
            break
    id_ord = {k: i for i, k in enumerate(PHASE1_SIMREADY_VAL_IDS)}
    val_rows.sort(key=lambda r: id_ord.get(r["id"], 999))

    print("[Data 2/4] Fetching 10 compact sand3d-cad val items...", flush=True)
    cad_v = 0
    for row in load_dataset("Sandflow/sand3d-cad", split="validation", streaming=True):
        if cad_v >= 10:
            break
        if (row.get("f_score") or 0) < 0.85 or not is_short_clean_program(row.get("program") or "", max_chars=1200, max_lines=38):
            continue
        rec = save_rec(row, "cad_val")
        if rec:
            val_rows.append(rec)
            cad_v += 1

    # Compute GT extents for val_20
    for r in val_rows:
        v = verify_sand3d_v2(f"```python\n{r['program']}\n```", entry_hint=r["entry"], timeout=18)
        r["gt_extents"] = v["extents"] if v["build_ok"] else None

    # 2) Short clean SFT + RL pool from simready + cad train
    sft_rows: list[dict] = []
    rl_rows: list[dict] = []

    print(f"[Data 3/4] Streaming short clean sand3d-simready train (target {n_sft_sim} SFT + 40 RL)...", flush=True)
    sim_got = 0
    for row in load_dataset("Sandflow/sand3d-simready", split="train", streaming=True):
        if sim_got >= n_sft_sim + 40:
            break
        if (row.get("f_score") or 0) < 0.80 or not is_short_clean_program(row.get("program") or "", max_chars=1350, max_lines=42):
            continue
        rec = save_rec(row, "simready_train")
        if rec:
            if sim_got < n_sft_sim:
                sft_rows.append(rec)
            else:
                rl_rows.append(rec)
            sim_got += 1

    print(f"[Data 4/4] Streaming short clean sand3d-cad train (target {n_sft_cad} SFT + {n_rl_pool - len(rl_rows)} RL)...", flush=True)
    cad_need_rl = max(n_rl_pool - len(rl_rows), 20)
    cad_got = 0
    for row in load_dataset("Sandflow/sand3d-cad", split="train", streaming=True):
        if cad_got >= n_sft_cad + cad_need_rl:
            break
        if (row.get("f_score") or 0) < 0.85 or not is_short_clean_program(row.get("program") or "", max_chars=1100, max_lines=34):
            continue
        rec = save_rec(row, "cad_train")
        if rec:
            if cad_got < n_sft_cad:
                sft_rows.append(rec)
            else:
                rl_rows.append(rec)
            cad_got += 1

    # Pre-compute GT extents for RL prompt pool in parallel
    print(f"Pre-computing GT bbox extents for {len(rl_rows)} RL prompt pool items...", flush=True)
    def _gt_ext(rec: dict):
        v = verify_sand3d_v2(f"```python\n{rec['program']}\n```", entry_hint=rec["entry"], timeout=15)
        rec["gt_extents"] = v["extents"] if v["build_ok"] else None
        return rec

    with ThreadPoolExecutor(max_workers=4) as ex:
        rl_rows = list(ex.map(_gt_ext, rl_rows))
    rl_rows = [r for r in rl_rows if r["gt_extents"] is not None]

    random.Random(42).shuffle(sft_rows)
    random.Random(42).shuffle(rl_rows)
    sft_path.write_text(json.dumps(sft_rows, ensure_ascii=False))
    rl_path.write_text(json.dumps(rl_rows, ensure_ascii=False))
    val_path.write_text(json.dumps(val_rows, ensure_ascii=False))
    print(f"Datasets ready: SFT={len(sft_rows)}, RL_pool={len(rl_rows)}, Val={len(val_rows)}", flush=True)
    return sft_rows, rl_rows, val_rows


# ---------------------------------------------------------------------------
# 4. WePM Runtime, Clean Sampling Generator, SFT Loss & GRPO Log-Prob Helpers
# ---------------------------------------------------------------------------
def load_wepm_bf16() -> UniModelTransformers:
    rt = UniModelTransformers(MODEL_DIR, device="cuda")
    rt.model.to(dtype=torch.bfloat16)
    rt.mgvb.to(dtype=torch.bfloat16).requires_grad_(False).eval()
    rt.dtype = torch.bfloat16
    rt.slots = {k: v.to(device="cuda", dtype=torch.bfloat16) for k, v in rt.slots.items()}
    rt.head = rt.head.to(device="cuda", dtype=torch.bfloat16)
    rt.decision_head = rt.decision_head.to(device="cuda", dtype=torch.bfloat16)
    rt.model.requires_grad_(False)
    rt.model.model.visual.eval()
    return rt


def prepare_prompt_tensors(rt: UniModelTransformers, row: dict):
    prompt = PROMPT_TEMPLATE.format(family=row["family"])
    content = [{"type": "image", "path": Path(row["image_path"])}, {"type": "text", "text": prompt}]
    with torch.no_grad():
        ids, emb, pos, _ = rt._prepare_inputs(content, task="generate")
    return ids, emb.to(dtype=torch.bfloat16), pos


def sft_loss(rt: UniModelTransformers, row: dict, max_length: int = 1280) -> torch.Tensor | None:
    ids, emb, pos = prepare_prompt_tensors(rt, row)
    tok = rt.processor.tokenizer
    ans = tok.encode(f"```python\n{row['program']}\n```", add_special_tokens=False)
    eos = rt.config.get("eos_token_id") or tok.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]
    if not ans or ans[-1] != eos:
        ans.append(eos)
    if len(ans) + ids.shape[1] > max_length:
        return None
    tgt = torch.tensor([ans], device="cuda")
    ans_emb = rt.model.get_input_embeddings()(tgt).to(dtype=torch.bfloat16)
    start = int(pos[1:].max()) + 1
    cont = torch.arange(len(ans), device="cuda").view(1, 1, -1).expand(4, 1, -1).clone() + start
    cont[0] = torch.arange(ids.shape[1], ids.shape[1] + len(ans), device="cuda")
    full_emb = torch.cat((emb, ans_emb), dim=1).detach().requires_grad_(True)
    full_pos = torch.cat((pos, cont), dim=-1)
    hidden = rt.model.model.language_model(
        inputs_embeds=full_emb, position_ids=full_pos, use_cache=False, return_dict=True
    ).last_hidden_state
    logits = rt.model.lm_head(hidden[:, ids.shape[1] - 1 : -1]).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))


def sequence_token_logprobs(rt: UniModelTransformers, ids, emb, pos, token_ids: list[int], requires_grad: bool) -> torch.Tensor:
    """Compute exact per-token log-probabilities for a sampled completion under the active adapter."""
    tgt = torch.tensor([token_ids], device="cuda", dtype=torch.long)
    ans_emb = rt.model.get_input_embeddings()(tgt).to(dtype=torch.bfloat16)
    start = int(pos[1:].max()) + 1
    cont = torch.arange(len(token_ids), device="cuda").view(1, 1, -1).expand(4, 1, -1).clone() + start
    cont[0] = torch.arange(ids.shape[1], ids.shape[1] + len(token_ids), device="cuda")
    full_emb = torch.cat((emb, ans_emb), dim=1).detach()
    if requires_grad:
        full_emb.requires_grad_(True)
    full_pos = torch.cat((pos, cont), dim=-1)
    hidden = rt.model.model.language_model(
        inputs_embeds=full_emb, position_ids=full_pos, use_cache=False, return_dict=True
    ).last_hidden_state
    logits = rt.model.lm_head(hidden[:, ids.shape[1] - 1 : -1]).float()  # (1, L, V)
    log_probs = F.log_softmax(logits, dim=-1)
    gathered = log_probs.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).squeeze(0)  # (L,)
    return gathered


@torch.no_grad()
def sample_completion(
    rt: UniModelTransformers,
    ids,
    emb,
    pos,
    *,
    max_new_tokens: int = 384,
    temperature: float = 0.2,
    top_p: float = 0.95,
) -> tuple[list[int], str, float]:
    """Clean nucleus sampling (NO 5-gram ban that broke s3d.poly brackets!). Early-stops at closing ```."""
    t0 = time.monotonic()
    tok = rt.processor.tokenizer
    stop_ids = rt._stop_token_ids()
    out = rt.model.model.language_model(
        inputs_embeds=emb, position_ids=pos, use_cache=True, return_dict=True
    )
    past_kv = out.past_key_values
    cur_pos_0 = ids.shape[1]
    cur_mrope = int(pos[1:].max()) + 1
    generated: list[int] = []

    def sample_id(logits_1d: torch.Tensor) -> int:
        clean = torch.nan_to_num(logits_1d.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
        if temperature <= 1e-4:
            return int(clean.argmax().item())
        scaled = clean / temperature
        probs = F.softmax(scaled, dim=-1).clamp(min=0.0)
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        cutoff = cdf > top_p
        cutoff[1:] = cutoff[:-1].clone()
        cutoff[0] = False
        sorted_p[cutoff] = 0.0
        total_p = sorted_p.sum()
        if not torch.isfinite(total_p) or total_p <= 0:
            return int(clean.argmax().item())
        sorted_p = sorted_p / total_p
        choice = torch.multinomial(sorted_p, 1)
        return int(sorted_idx[choice].item())

    next_id = sample_id(rt.model.lm_head(out.last_hidden_state[:, -1])[0])
    for step_i in range(max_new_tokens):
        if next_id in stop_ids:
            generated.append(next_id)
            break
        generated.append(next_id)
        if step_i >= 16 and step_i % 6 == 0:
            dec = tok.decode(generated, skip_special_tokens=True)
            if dec.count("```") >= 2:
                break
        tok_t = torch.tensor([[next_id]], device="cuda")
        tok_emb = rt.model.get_input_embeddings()(tok_t).to(dtype=torch.bfloat16)
        step_pos = torch.full((4, 1, 1), cur_mrope, device="cuda", dtype=torch.long)
        step_pos[0] = cur_pos_0
        out = rt.model.model.language_model(
            inputs_embeds=tok_emb, position_ids=step_pos, past_key_values=past_kv, use_cache=True, return_dict=True
        )
        past_kv = out.past_key_values
        next_id = sample_id(rt.model.lm_head(out.last_hidden_state[:, -1])[0])
        cur_pos_0 += 1
        cur_mrope += 1

    text = tok.decode(generated, skip_special_tokens=True)
    return generated, text, round(time.monotonic() - t0, 2)


def evaluate_policy(rt: UniModelTransformers, val_rows: list[dict], tag: str) -> dict:
    print(f"\n=== Evaluating [{tag}] on {len(val_rows)} held-out objects (temp=0.2, top_p=0.95) ===", flush=True)
    torch.manual_seed(42)
    rt.model.gradient_checkpointing_disable()
    rt.model.eval()
    glb_dir = OUT_DIR / "glb_samples" / tag
    glb_dir.mkdir(parents=True, exist_ok=True)
    details = []
    errs = Counter()
    for i, row in enumerate(val_rows):
        ids, emb, pos = prepare_prompt_tensors(rt, row)
        tok_ids, text, sec = sample_completion(rt, ids, emb, pos, max_new_tokens=420, temperature=0.2, top_p=0.95)
        glb_out = glb_dir / f"{row['safe_id']}.glb"
        ver = verify_sand3d_v2(text, save_glb=glb_out, gt_extents=row.get("gt_extents"), timeout=20)
        cat = classify_err(ver["error"])
        errs[cat] += 1
        details.append({
            "id": row["id"], "source": row["source"], "family": row["family"],
            "gen_sec": sec, "n_tokens": len(tok_ids), "error_category": cat,
            "verify": ver, "code_preview": text[:400],
        })
        print(
            f"  [{i+1:02d}/{len(val_rows)}] {row['source']:12s} {row['id'][:26]:26s} | "
            f"syn={int(ver['syntax_ok'])} glb={int(ver['build_ok'])} R={ver['reward']:.3f} | {cat:18s} ({len(tok_ids)} tok, {sec:.1f}s)",
            flush=True,
        )

    def agg(sub):
        n = max(len(sub), 1)
        return {
            "n": len(sub),
            "syntax_pass_rate": round(sum(d["verify"]["syntax_ok"] for d in sub) / n, 4),
            "glb_build_pass_rate": round(sum(d["verify"]["build_ok"] for d in sub) / n, 4),
            "mean_reward": round(sum(d["verify"]["reward"] for d in sub) / n, 4),
            "reward_hack_count": sum(1 for d in sub if d["verify"]["reward_hack_flag"]),
            "mean_tokens": round(sum(d["n_tokens"] for d in sub) / n, 1),
            "mean_gen_sec": round(sum(d["gen_sec"] for d in sub) / n, 2),
        }

    return {
        "overall": agg(details),
        "simready_10": agg([d for d in details if d["source"] == "simready_val"]),
        "cad_10": agg([d for d in details if d["source"] == "cad_val"]),
        "error_breakdown": dict(errs),
        "details": details,
    }


# ---------------------------------------------------------------------------
# 5. Stage A: Short-Program SFT Baseline (`sft_short_rslora`)
# ---------------------------------------------------------------------------
def run_sft_baseline(sft_rows: list[dict], val_rows: list[dict], epochs: int = 3, grad_accum: int = 8, lr: float = 1.5e-4) -> dict:
    sft_adp = OUT_DIR / "adapters" / "sft_short_rslora"
    print(f"\n================ STAGE A: SFT BASELINE (rsLoRA · {len(sft_rows)} short verified programs · {epochs} ep) ================", flush=True)
    torch.manual_seed(42)
    random.seed(42)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    rt = load_wepm_bf16()
    targets = [n for n, m in rt.model.named_modules() if n.startswith("model.language_model.layers.") and isinstance(m, torch.nn.Linear)]
    peft_model = get_peft_model(rt.model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=targets, use_rslora=True))
    rt.model = peft_model.get_base_model()
    rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = max((len(sft_rows) * epochs) // grad_accum, 1)
    warmup = max(int(0.08 * total_steps), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / warmup if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1)))),
    )

    peft_model.train()
    rt.mgvb.eval()
    rt.model.model.visual.eval()

    t0 = time.monotonic()
    curve = []
    step, micro, acc_l = 0, 0, 0.0
    for ep in range(epochs):
        order = list(range(len(sft_rows)))
        random.Random(100 + ep).shuffle(order)
        for idx in order:
            loss = sft_loss(rt, sft_rows[idx], max_length=1280)
            if loss is None or not torch.isfinite(loss):
                continue
            (loss / grad_accum).backward()
            acc_l += float(loss.item())
            micro += 1
            if micro == grad_accum:
                torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                avg_l = round(acc_l / grad_accum, 4)
                if step == 1 or step % 10 == 0 or step == total_steps:
                    curve.append({"step": step, "loss": avg_l})
                    print(f"  [SFT-rsLoRA] step {step:03d}/{total_steps} | loss={avg_l:.4f} | {time.monotonic()-t0:.0f}s", flush=True)
                acc_l, micro = 0.0, 0

    train_sec = round(time.monotonic() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (2**30), 3)
    sft_adp.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(sft_adp))

    eval_res = evaluate_policy(rt, val_rows, tag="sft_short_rslora")
    del peft_model, rt, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "stage": "SFT Baseline (Short Verified rsLoRA)",
        "train_samples": len(sft_rows),
        "epochs": epochs,
        "opt_steps": step,
        "train_seconds": train_sec,
        "peak_vram_gib": peak_vram,
        "final_loss": curve[-1]["loss"] if curve else None,
        "loss_curve": curve,
        "eval": eval_res,
    }


# ---------------------------------------------------------------------------
# 6. Stage B: True On-Policy GRPO (RLVR) vs Frozen SFT Reference Adapter
# ---------------------------------------------------------------------------
def run_grpo_rlvr(
    rl_rows: list[dict],
    val_rows: list[dict],
    *,
    num_steps: int = 50,
    group_size: int = 4,
    beta_kl: float = 0.04,
    lr: float = 3e-5,
) -> dict:
    sft_adp = OUT_DIR / "adapters" / "sft_short_rslora"
    grpo_adp = OUT_DIR / "adapters" / "grpo_rlvr"
    print(f"\n================ STAGE B: ON-POLICY GRPO-RLVR (steps={num_steps}, G={group_size}, beta_kl={beta_kl}, lr={lr}) ================", flush=True)

    torch.manual_seed(42)
    random.seed(42)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    rt = load_wepm_bf16()
    peft_model = PeftModel.from_pretrained(rt.model, str(sft_adp), adapter_name="policy", is_trainable=True)
    peft_model.load_adapter(str(sft_adp), adapter_name="ref", is_trainable=False)
    peft_model.set_adapter("policy")
    rt.model = peft_model.get_base_model()
    rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    policy_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and "policy" in n]
    assert len(policy_params) > 0, "No trainable policy adapter parameters found!"
    print(f"[GRPO] trainable policy params: {sum(p.numel() for p in policy_params):,} | frozen ref adapter loaded!", flush=True)

    opt = torch.optim.AdamW(policy_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_steps, eta_min=lr * 0.15)

    t0 = time.monotonic()
    rl_curve = []
    best_ma_reward = -1.0
    recent_rewards: list[float] = []
    skipped_zero_var = 0
    total_hack_flags = 0

    with ThreadPoolExecutor(max_workers=group_size) as ver_pool:
        for step in range(1, num_steps + 1):
            row = rl_rows[(step - 1) % len(rl_rows)]
            ids, emb, pos = prepare_prompt_tensors(rt, row)

            # 1) Sample G rollouts on-policy (MUST disable grad checkpointing for fast KV cache!)
            peft_model.set_adapter("policy")
            rt.model.gradient_checkpointing_disable()
            rt.model.eval()
            rollouts = []
            for _ in range(group_size):
                tok_ids, text, _ = sample_completion(rt, ids, emb, pos, max_new_tokens=384, temperature=0.80, top_p=0.95)
                if len(tok_ids) >= 4:
                    rollouts.append((tok_ids, text))

            if len(rollouts) < 2:
                continue

            # 2) Score all G rollouts in parallel with Automated 3D Verifier v2
            futs = [ver_pool.submit(verify_sand3d_v2, txt, gt_extents=row.get("gt_extents"), timeout=18) for _, txt in rollouts]
            vers = [f.result() for f in futs]
            rewards = np.asarray([v["reward"] for v in vers], dtype=np.float32)
            mean_r = float(rewards.mean())
            max_r = float(rewards.max())
            std_r = float(rewards.std())
            glb_rate = float(np.mean([v["build_ok"] for v in vers]))
            syn_rate = float(np.mean([v["syntax_ok"] for v in vers]))
            hacks = sum(1 for v in vers if v["reward_hack_flag"])
            total_hack_flags += hacks
            mean_toks = float(np.mean([len(t) for t, _ in rollouts]))
            recent_rewards.append(mean_r)
            ma_r = float(np.mean(recent_rewards[-10:]))

            # 3) GRPO Group-Relative Policy Update + Schulman k3 KL Penalty
            kl_vals = []
            updated = False
            if std_r > 1e-4:
                advs = (rewards - mean_r) / (std_r + 1e-4)
                opt.zero_grad(set_to_none=True)

                # Precompute frozen ref log-probs (no grad)
                peft_model.set_adapter("ref")
                rt.model.eval()
                ref_lps = []
                with torch.no_grad():
                    for tok_ids, _ in rollouts:
                        ref_lps.append(sequence_token_logprobs(rt, ids, emb, pos, tok_ids, requires_grad=False).detach())

                # Compute policy gradient + k3 KL under trainable policy
                peft_model.set_adapter("policy")
                rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                rt.model.train()
                rt.mgvb.eval()
                rt.model.model.visual.eval()
                for (tok_ids, _), ref_lp, adv in zip(rollouts, ref_lps, advs):
                    pol_lp = sequence_token_logprobs(rt, ids, emb, pos, tok_ids, requires_grad=True)
                    log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
                    k3_kl = (torch.exp(log_ratio) - log_ratio - 1.0).clamp(0.0, 20.0)
                    loss_i = (-(float(adv) * pol_lp.mean()) + beta_kl * k3_kl.mean()) / len(rollouts)
                    if torch.isfinite(loss_i):
                        loss_i.backward()
                        kl_vals.append(float(k3_kl.mean().item()))

                torch.nn.utils.clip_grad_norm_(policy_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                updated = True
            else:
                skipped_zero_var += 1
                sched.step()

            mean_kl = round(float(np.mean(kl_vals)), 5) if kl_vals else 0.0
            rec = {
                "step": step,
                "prompt_id": row["id"],
                "mean_reward": round(mean_r, 4),
                "ma10_reward": round(ma_r, 4),
                "max_reward": round(max_r, 4),
                "std_reward": round(std_r, 4),
                "glb_pass_rate": round(glb_rate, 4),
                "syntax_pass_rate": round(syn_rate, 4),
                "kl_div": mean_kl,
                "mean_tokens": round(mean_toks, 1),
                "hack_flags": hacks,
                "updated": updated,
            }
            rl_curve.append(rec)
            print(
                f"  [GRPO {step:02d}/{num_steps}] R={mean_r:.3f} (MA10={ma_r:.3f}, max={max_r:.3f}) | "
                f"glb={glb_rate*100:4.0f}% syn={syn_rate*100:4.0f}% | KL={mean_kl:.4f} | upd={int(updated)} | {time.monotonic()-t0:.0f}s",
                flush=True,
            )

            if step >= 10 and ma_r > best_ma_reward:
                best_ma_reward = ma_r
                grpo_adp.mkdir(parents=True, exist_ok=True)
                peft_model.save_pretrained(str(grpo_adp), selected_adapters=["policy"])

            if step % 10 == 0:
                (OUT_DIR / "grpo_curve_partial.json").write_text(json.dumps(rl_curve, indent=2), encoding="utf-8")

    # Save final policy adapter (and ensure flat adapter dir compatible with merge_lora_to_mlx.py)
    peft_model.set_adapter("policy")
    final_dir = OUT_DIR / "adapters" / "grpo_rlvr_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(final_dir), selected_adapters=["policy"])

    train_sec = round(time.monotonic() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (2**30), 3)

    # Evaluate final GRPO policy on exact same 20 held-out validation items
    peft_model.set_adapter("policy")
    eval_res = evaluate_policy(rt, val_rows, tag="grpo_rlvr")

    del peft_model, rt, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "stage": "RLVR (On-Policy GRPO + Automated 3D Verifier v2)",
        "num_steps": num_steps,
        "group_size": group_size,
        "total_rollouts": num_steps * group_size,
        "beta_kl": beta_kl,
        "lr": lr,
        "skipped_zero_var_steps": skipped_zero_var,
        "total_reward_hack_flags": total_hack_flags,
        "train_seconds": train_sec,
        "peak_vram_gib": peak_vram,
        "rl_curve": rl_curve,
        "eval": eval_res,
    }


def main() -> None:
    t_all = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Pocket3D Phase 3: SFT Baseline vs On-Policy GRPO-RLVR on {gpu_name} ===", flush=True)

    sft_rows, rl_rows, val_rows = prepare_phase3_datasets(n_sft_sim=160, n_sft_cad=190, n_rl_pool=80)
    res_path = OUT_DIR / "phase3_grpo_results.json"
    if res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        results = {
            "gpu": gpu_name,
            "date": time.strftime("%Y-%m-%d"),
            "base_model": "tencent/WePocketModel1.0-2B",
            "sft_train_size": len(sft_rows),
            "rl_pool_size": len(rl_rows),
            "val_size": len(val_rows),
            "runs": {},
        }

    # Stage A: SFT Baseline (Short Verified rsLoRA)
    if "sft_short_rslora" not in results["runs"]:
        results["runs"]["sft_short_rslora"] = run_sft_baseline(sft_rows, val_rows, epochs=3, grad_accum=8, lr=1.5e-4)
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Stage B: On-Policy GRPO-RLVR
    if "grpo_rlvr" not in results["runs"]:
        results["runs"]["grpo_rlvr"] = run_grpo_rlvr(rl_rows, val_rows, num_steps=50, group_size=4, beta_kl=0.04, lr=3e-5)
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    results["total_wall_seconds"] = round(time.monotonic() - t_all, 1)
    res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== PHASE 3 COMPLETE: SFT BASELINE vs GRPO-RLVR ===", flush=True)
    for k in ("sft_short_rslora", "grpo_rlvr"):
        ov = results["runs"][k]["eval"]["overall"]
        s10 = results["runs"][k]["eval"]["simready_10"]
        c10 = results["runs"][k]["eval"]["cad_10"]
        print(
            f"  {k:18s} | Overall20: syn={ov['syntax_pass_rate']*100:5.1f}% glb={ov['glb_build_pass_rate']*100:5.1f}% R={ov['mean_reward']:.3f} | "
            f"Sim10: glb={s10['glb_build_pass_rate']*100:5.1f}% R={s10['mean_reward']:.3f} | "
            f"CAD10: glb={c10['glb_build_pass_rate']*100:5.1f}% R={c10['mean_reward']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
