"""Phase 2: Fair 4-Way LoRA Family Ablation (LoRA vs QLoRA vs DoRA vs rsLoRA) on WePM-1.0-2B + sand3d.

Runs on a single Colab Pro GPU (A100 / L4 / G4).
Outputs -> /content/pocket3d_out/
  - phase2_ablation_results.json (loss curves, VRAM, time, eval metrics on 20 held-out val items)
  - adapters/{lora,qlora,dora,rslora}/ (PEFT adapter_model.safetensors + adapter_config.json)
  - glb_samples/*.glb (verified generated 3D models for Phase 5 Three.js showcase)
"""
from __future__ import annotations

import ast
import gc
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. Bootstrap Colab environment
# ---------------------------------------------------------------------------
OUT_DIR = Path("/content/pocket3d_out")
DATA_CACHE = Path("/content/pocket3d_sft_data")
MODEL_DIR = Path("/content/WePocketModel1.0-2B")
REPO_DIR = Path("/content/WePocketModel")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_CACHE.mkdir(parents=True, exist_ok=True)


def _sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def bootstrap() -> None:
    try:
        import peft, bitsandbytes, sand3d, trimesh, datasets  # noqa: F401
    except ImportError:
        _sh(
            "pip install -q --upgrade transformers peft bitsandbytes accelerate "
            "datasets trimesh sand3d==1.7.0 'Pillow==12.3.0' pillow-heif"
        )
    if not REPO_DIR.exists():
        _sh(f"git clone --depth 1 https://github.com/Tencent/WePocketModel.git {REPO_DIR}")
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
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from checkpoint import WePMCheckpoint
from runtime import UniModelTransformers
from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

# ---------------------------------------------------------------------------
# 1. Exact Phase 1 Eval IDs (apples-to-apples comparison!) + Curated SFT Data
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
    "Write a concise, valid `sand3d` Python program (`import sand3d as s3d`) "
    "to model the {family} shown in the image. "
    "Define a zero-argument entry function returning `s3d.assembly(...)`. "
    "Output ONLY a single ```python ... ``` code block."
)


def is_clean_sand3d_program(code: str, min_chars: int = 180, max_chars: int = 2200) -> bool:
    if not code or not (min_chars <= len(code) <= max_chars):
        return False
    if "import sand3d" not in code:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def prepare_datasets(n_sim_train: int = 300, n_cad_train: int = 300, n_cad_val: int = 10) -> tuple[list[dict], list[dict]]:
    train_manifest = DATA_CACHE / "train_sft.json"
    val_manifest = DATA_CACHE / "val_eval.json"
    img_dir = DATA_CACHE / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if train_manifest.exists() and val_manifest.exists():
        return json.loads(train_manifest.read_text()), json.loads(val_manifest.read_text())

    train_rows: list[dict] = []
    val_rows: list[dict] = []

    def save_row(row: dict, source_tag: str, bucket: list[dict]) -> bool:
        img = row.get("render")
        prog = (row.get("program") or "").strip()
        if img is None or not prog:
            return False
        safe_id = row["id"].replace("/", "_")
        img_path = img_dir / f"{safe_id}.png"
        if not img_path.exists():
            img.convert("RGB").save(img_path)
        bucket.append(
            {
                "id": row["id"],
                "safe_id": safe_id,
                "source": source_tag,
                "family": row.get("family") or "3D object",
                "entry": row.get("entry") or "",
                "f_score": row.get("f_score"),
                "image_path": str(img_path),
                "program": prog,
            }
        )
        return True

    # A) Exact 10 Phase 1 simready validation items
    print("[Data 1/4] Fetching exact 10 Phase 1 simready validation samples...", flush=True)
    target_set = set(PHASE1_SIMREADY_VAL_IDS)
    ds_sim_val = load_dataset("Sandflow/sand3d-simready", split="validation", streaming=True)
    for row in ds_sim_val:
        if row["id"] in target_set:
            save_row(row, "simready_val", val_rows)
        if len(val_rows) >= len(target_set):
            break
    # Preserve exact Phase 1 order
    id_order = {k: i for i, k in enumerate(PHASE1_SIMREADY_VAL_IDS)}
    val_rows.sort(key=lambda r: id_order.get(r["id"], 999))

    # B) 10 compact sand3d-cad validation items (unseen CAD generalization)
    print(f"[Data 2/4] Fetching {n_cad_val} compact sand3d-cad validation samples...", flush=True)
    ds_cad_val = load_dataset("Sandflow/sand3d-cad", split="validation", streaming=True)
    cad_val_count = 0
    for row in ds_cad_val:
        if cad_val_count >= n_cad_val:
            break
        if (row.get("f_score") or 0) < 0.85:
            continue
        if not is_clean_sand3d_program(row.get("program") or "", min_chars=180, max_chars=1800):
            continue
        if save_row(row, "cad_val", val_rows):
            cad_val_count += 1

    # C) Curated simready train
    print(f"[Data 3/4] Fetching {n_sim_train} clean sand3d-simready train samples...", flush=True)
    ds_sim_tr = load_dataset("Sandflow/sand3d-simready", split="train", streaming=True)
    sim_count = 0
    for row in ds_sim_tr:
        if sim_count >= n_sim_train:
            break
        if (row.get("f_score") or 0) < 0.80:
            continue
        if not is_clean_sand3d_program(row.get("program") or "", min_chars=180, max_chars=2200):
            continue
        if save_row(row, "simready_train", train_rows):
            sim_count += 1

    # D) Curated cad train
    print(f"[Data 4/4] Fetching {n_cad_train} clean sand3d-cad train samples...", flush=True)
    ds_cad_tr = load_dataset("Sandflow/sand3d-cad", split="train", streaming=True)
    cad_count = 0
    for row in ds_cad_tr:
        if cad_count >= n_cad_train:
            break
        if (row.get("f_score") or 0) < 0.85:
            continue
        if not is_clean_sand3d_program(row.get("program") or "", min_chars=180, max_chars=2200):
            continue
        if save_row(row, "cad_train", train_rows):
            cad_count += 1

    random.Random(42).shuffle(train_rows)
    train_manifest.write_text(json.dumps(train_rows, ensure_ascii=False))
    val_manifest.write_text(json.dumps(val_rows, ensure_ascii=False))
    print(f"Prepared SFT dataset: train={len(train_rows)} (sim={sim_count}, cad={cad_count}), val={len(val_rows)}", flush=True)
    return train_rows, val_rows


# ---------------------------------------------------------------------------
# 2. Isolated Automated 3D Verifier (matches Phase 1 v1 exactly)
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
print("__VJSON__" + json.dumps({"entry": entry_hint, "mesh_count": int(mesh_count), "verts": int(verts), "faces": int(faces), "extents": [round(float(x), 4) for x in ext], "vol": round(float(ext[0]*ext[1]*ext[2]), 6)}))
'''


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def verify_sand3d(raw_text: str, save_glb: Path | None = None, gt_extents: list[float] | None = None, entry_hint: str | None = None, timeout: int = 20) -> dict:
    code = extract_code(raw_text)
    res = {"reward": 0.0, "r_syntax": 0.0, "r_build": 0.0, "r_geometry": 0.0, "syntax_ok": False, "build_ok": False, "error": None, "faces": 0, "mesh_count": 0, "extents": [], "aspect_sim": None}
    if not code:
        res["error"] = "Empty code"
        return res
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        res["error"] = f"SyntaxError: {e.msg}"
        return res

    imports_s3d, has_def = False, False
    ops = set()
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
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                res["error"] = f"Banned call: {node.func.id}"
                return res
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in ("s3d", "sand3d"):
                ops.add(node.func.attr)

    if not imports_s3d or not has_def:
        res["error"] = "Missing import sand3d or def"
        return res

    res["syntax_ok"] = True
    res["r_syntax"] = 0.20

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
            res["reward"] = 0.20
            return res

        payload = None
        for ln in p.stdout.splitlines():
            if ln.startswith("__VJSON__"):
                payload = json.loads(ln[9:])
                break
        if p.returncode != 0 or payload is None:
            tail = (p.stderr or p.stdout).strip().splitlines()[-2:]
            res["error"] = " | ".join(tail)
            res["reward"] = 0.20
            if save_glb and gf.exists():
                gf.unlink(missing_ok=True)
            return res

        res["faces"] = payload["faces"]
        res["mesh_count"] = payload["mesh_count"]
        res["extents"] = payload["extents"]
        if payload["faces"] > 0 and payload["vol"] > 0:
            res["build_ok"] = True
            res["r_build"] = 0.40
            r_div = 0.15 * min(len(ops) / 4.0, 1.0)
            mn, mx = min(payload["extents"]), max(payload["extents"])
            r_prop = 0.15 if (mn > 1e-4 and mx / max(mn, 1e-6) < 100.0 and payload["faces"] >= 24) else 0.05
            if gt_extents and len(gt_extents) == 3:
                a = sorted([max(x, 1e-6) for x in payload["extents"]])
                b = sorted([max(x, 1e-6) for x in gt_extents])
                sim = sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)) + 1e-12)
                res["aspect_sim"] = round(sim, 4)
                r_align = 0.10 * max(0.0, (sim - 0.5) / 0.5)
            else:
                r_align = 0.10 if (payload["mesh_count"] >= 2 or payload["faces"] >= 100) else 0.05
            res["r_geometry"] = round(r_div + r_prop + r_align, 4)
        res["reward"] = round(res["r_syntax"] + res["r_build"] + res["r_geometry"], 4)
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
# 3. WePM Runtime Loader (BF16 or 4-bit QLoRA) + Generation & Training Helpers
# ---------------------------------------------------------------------------
def load_wepm_runtime(quantize_4bit: bool = False) -> UniModelTransformers:
    if not quantize_4bit:
        rt = UniModelTransformers(MODEL_DIR, device="cuda")
        rt.model.to(dtype=torch.bfloat16)
    else:
        # Load runtime helpers on CPU, then swap backbone to 4-bit NF4 bitsandbytes model on CUDA
        rt = UniModelTransformers(MODEL_DIR, device="cpu")
        del rt.model
        gc.collect()
        torch.cuda.empty_cache()
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        ckpt = WePMCheckpoint(MODEL_DIR)
        with ckpt.backbone_directory() as backbone_dir:
            rt.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                backbone_dir,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
        rt.model = prepare_model_for_kbit_training(rt.model, use_gradient_checkpointing=True)
        rt.model.get_input_embeddings().to(dtype=torch.bfloat16)
        rt.device = torch.device("cuda")
        rt.mgvb.to(device="cuda")

    rt.mgvb.to(dtype=torch.bfloat16).requires_grad_(False).eval()
    rt.dtype = torch.bfloat16
    rt.slots = {k: v.to(device="cuda", dtype=torch.bfloat16) for k, v in rt.slots.items()}
    rt.head = rt.head.to(device="cuda", dtype=torch.bfloat16)
    rt.decision_head = rt.decision_head.to(device="cuda", dtype=torch.bfloat16)
    rt.model.requires_grad_(False)
    rt.model.model.visual.eval()
    return rt


def attach_adapter(rt: UniModelTransformers, variant: str, rank: int = 16, alpha: int = 32):
    targets = [
        n for n, m in rt.model.named_modules()
        if n.startswith("model.language_model.layers.") and isinstance(m, torch.nn.Linear)
    ]
    kwargs = dict(r=rank, lora_alpha=alpha, lora_dropout=0.05, bias="none", target_modules=targets)
    if variant == "dora":
        kwargs["use_dora"] = True
    elif variant == "rslora":
        kwargs["use_rslora"] = True
    peft_model = get_peft_model(rt.model, LoraConfig(**kwargs))
    rt.model = peft_model.get_base_model()
    if variant != "qlora":
        rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return peft_model, targets


def compute_generation_loss(rt: UniModelTransformers, peft_model, row: dict, max_length: int = 1536) -> torch.Tensor | None:
    prompt = PROMPT_TEMPLATE.format(family=row["family"])
    content = [{"type": "image", "path": Path(row["image_path"])}, {"type": "text", "text": prompt}]
    with torch.no_grad():
        ids, emb, pos, _ = rt._prepare_inputs(content, task="generate")
    emb = emb.to(dtype=torch.bfloat16)
    tok = rt.processor.tokenizer
    answer_text = f"```python\n{row['program']}\n```"
    ans = tok.encode(answer_text, add_special_tokens=False)
    eos = rt.config.get("eos_token_id") or tok.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]
    if not ans or ans[-1] != eos:
        ans.append(eos)
    if len(ans) + ids.shape[1] > max_length:
        return None

    tgt = torch.tensor([ans], device="cuda")
    base = rt.model
    ans_emb = base.get_input_embeddings()(tgt).to(dtype=torch.bfloat16)
    start = int(pos[1:].max()) + 1
    cont = torch.arange(len(ans), device="cuda").view(1, 1, -1).expand(4, 1, -1).clone() + start
    cont[0] = torch.arange(ids.shape[1], ids.shape[1] + len(ans), device="cuda")

    full_emb = torch.cat((emb, ans_emb), dim=1).detach().requires_grad_(True)
    full_pos = torch.cat((pos, cont), dim=-1)
    hidden = base.model.language_model(
        inputs_embeds=full_emb, position_ids=full_pos, use_cache=False, return_dict=True
    ).last_hidden_state
    logits = base.lm_head(hidden[:, ids.shape[1] - 1 : -1]).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))


@torch.no_grad()
def generate_code(rt: UniModelTransformers, model_for_lm, row: dict, max_new_tokens: int = 640) -> tuple[str, float]:
    t0 = time.monotonic()
    prompt = PROMPT_TEMPLATE.format(family=row["family"])
    content = [{"type": "image", "path": Path(row["image_path"])}, {"type": "text", "text": prompt}]
    ids, emb, pos, _ = rt._prepare_inputs(content, task="generate")
    emb = emb.to(dtype=torch.bfloat16)
    tok = rt.processor.tokenizer
    stop_ids = rt._stop_token_ids()
    base = rt.model

    out = base.model.language_model(
        inputs_embeds=emb, position_ids=pos, use_cache=True, return_dict=True
    )
    past_kv = out.past_key_values
    generated: list[int] = []
    cur_pos_0 = ids.shape[1]
    cur_mrope = int(pos[1:].max()) + 1

    def pick_next(logits_1d: torch.Tensor) -> int:
        scores = logits_1d.float().clone()
        # Gentle repetition penalty on last 48 tokens + 5-gram no-repeat guard
        if generated:
            for tid in set(generated[-48:]):
                scores[tid] = scores[tid] / 1.08 if scores[tid] > 0 else scores[tid] * 1.08
            if len(generated) >= 4:
                prefix = tuple(generated[-4:])
                banned = set()
                for i in range(len(generated) - 4):
                    if tuple(generated[i : i + 4]) == prefix:
                        banned.add(generated[i + 4])
                for tid in banned:
                    scores[tid] = -1e9
        return int(scores.argmax().item())

    next_id = pick_next(base.lm_head(out.last_hidden_state[:, -1])[0])
    fence_tok = tok.encode("```", add_special_tokens=False)

    for step_i in range(max_new_tokens):
        if next_id in stop_ids:
            break
        generated.append(next_id)
        # Early stop once closing ``` appears after opening ```python
        if step_i >= 12 and step_i % 4 == 0:
            dec_now = tok.decode(generated, skip_special_tokens=True)
            if dec_now.count("```") >= 2:
                break
        tok_t = torch.tensor([[next_id]], device="cuda")
        tok_emb = base.get_input_embeddings()(tok_t).to(dtype=torch.bfloat16)
        step_pos = torch.full((4, 1, 1), cur_mrope, device="cuda", dtype=torch.long)
        step_pos[0] = cur_pos_0
        out = base.model.language_model(
            inputs_embeds=tok_emb, position_ids=step_pos, past_key_values=past_kv, use_cache=True, return_dict=True
        )
        past_kv = out.past_key_values
        next_id = pick_next(base.lm_head(out.last_hidden_state[:, -1])[0])
        cur_pos_0 += 1
        cur_mrope += 1

    text = tok.decode(generated, skip_special_tokens=True)
    return text, round(time.monotonic() - t0, 2)


def evaluate_model(rt, model_for_lm, val_rows: list[dict], gt_extents_map: dict, tag: str) -> dict:
    print(f"\n--- Evaluating [{tag}] on {len(val_rows)} held-out validation samples ---", flush=True)
    model_for_lm.eval()
    glb_dir = OUT_DIR / "glb_samples" / tag
    glb_dir.mkdir(parents=True, exist_ok=True)
    details = []
    errs = Counter()
    for i, row in enumerate(val_rows):
        text, sec = generate_code(rt, model_for_lm, row, max_new_tokens=640)
        glb_out = glb_dir / f"{row['safe_id']}.glb"
        ver = verify_sand3d(text, save_glb=glb_out, gt_extents=gt_extents_map.get(row["id"]), timeout=20)
        cat = classify_err(ver["error"])
        errs[cat] += 1
        details.append({"id": row["id"], "source": row["source"], "family": row["family"], "gen_sec": sec, "error_category": cat, "verify": ver, "code_preview": text[:300]})
        print(f"  [{i+1:02d}/{len(val_rows)}] {row['source']:12s} {row['id'][:28]:28s} | syn={int(ver['syntax_ok'])} glb={int(ver['build_ok'])} R={ver['reward']:.3f} | {cat} ({sec:.1f}s)", flush=True)

    def agg(sub):
        n = max(len(sub), 1)
        return {
            "n": len(sub),
            "syntax_pass_rate": round(sum(d["verify"]["syntax_ok"] for d in sub) / n, 4),
            "glb_build_pass_rate": round(sum(d["verify"]["build_ok"] for d in sub) / n, 4),
            "mean_reward": round(sum(d["verify"]["reward"] for d in sub) / n, 4),
            "mean_gen_sec": round(sum(d["gen_sec"] for d in sub) / n, 2),
        }

    sim_sub = [d for d in details if d["source"] == "simready_val"]
    cad_sub = [d for d in details if d["source"] == "cad_val"]
    return {
        "overall": agg(details),
        "simready_10": agg(sim_sub),
        "cad_10": agg(cad_sub),
        "error_breakdown": dict(errs),
        "details": details,
    }


def train_and_eval_variant(variant: str, train_rows: list[dict], val_rows: list[dict], gt_extents_map: dict, epochs: int = 2, grad_accum: int = 8, lr: float = 1.5e-4) -> dict:
    print(f"\n============================================================", flush=True)
    print(f"  VARIANT: {variant.upper()} | epochs={epochs} | grad_accum={grad_accum} | lr={lr}", flush=True)
    print(f"============================================================", flush=True)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    rt = load_wepm_runtime(quantize_4bit=(variant == "qlora"))
    peft_model, targets = attach_adapter(rt, variant=variant, rank=16, alpha=32)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    print(f"[{variant}] trainable={trainable:,} / {total:,} ({100*trainable/total:.2f}%) | targets={len(targets)}", flush=True)

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_opt_steps = max((len(train_rows) * epochs) // grad_accum, 1)
    warmup_steps = max(int(0.08 * total_opt_steps), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(total_opt_steps - warmup_steps, 1)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    peft_model.train()
    rt.mgvb.eval()
    rt.model.model.visual.eval()

    t_train = time.monotonic()
    loss_curve = []
    opt_step = 0
    accum_loss = 0.0
    micro_in_step = 0
    skipped = 0

    for ep in range(epochs):
        order = list(range(len(train_rows)))
        random.Random(42 + ep).shuffle(order)
        for idx in order:
            loss = compute_generation_loss(rt, peft_model, train_rows[idx], max_length=1536)
            if loss is None or not torch.isfinite(loss):
                skipped += 1
                continue
            (loss / grad_accum).backward()
            accum_loss += float(loss.item())
            micro_in_step += 1

            if micro_in_step == grad_accum:
                torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                avg_l = round(accum_loss / grad_accum, 4)
                if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_opt_steps:
                    cur_lr = sched.get_last_lr()[0]
                    loss_curve.append({"step": opt_step, "epoch": round(ep + (idx + 1) / len(train_rows), 2), "loss": avg_l, "lr": round(cur_lr, 7)})
                    print(f"  [{variant}] step {opt_step:03d}/{total_opt_steps} | loss={avg_l:.4f} | lr={cur_lr:.2e} | {time.monotonic()-t_train:.0f}s", flush=True)
                accum_loss = 0.0
                micro_in_step = 0

    if micro_in_step > 0:
        torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_step += 1

    train_seconds = round(time.monotonic() - t_train, 1)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (2**30), 3)

    # Save PEFT adapter
    adp_dir = OUT_DIR / "adapters" / variant
    adp_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(adp_dir))

    # Evaluate on held-out 20 val samples
    eval_res = evaluate_model(rt, peft_model, val_rows, gt_extents_map, tag=variant)

    del peft_model, rt, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "variant": variant,
        "rank": 16,
        "alpha": 32,
        "epochs": epochs,
        "opt_steps": opt_step,
        "skipped_long_samples": skipped,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100.0 * trainable / total, 3),
        "train_seconds": train_seconds,
        "peak_vram_gib": peak_vram_gib,
        "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "loss_curve": loss_curve,
        "eval": eval_res,
    }


def main() -> None:
    t_all = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Pocket3D Phase 2: 4-Way LoRA Ablation on {gpu_name} ===", flush=True)

    train_rows, val_rows = prepare_datasets(n_sim_train=300, n_cad_train=300, n_cad_val=10)

    # Compute GT bounding-box extents for all 20 val samples
    print("Computing ground-truth GLB extents for 20 validation samples...", flush=True)
    gt_extents_map = {}
    for r in val_rows:
        v = verify_sand3d(f"```python\n{r['program']}\n```", entry_hint=r.get("entry"), timeout=20)
        if v["build_ok"]:
            gt_extents_map[r["id"]] = v["extents"]
    print(f"Verified GT extents for {len(gt_extents_map)}/{len(val_rows)} val items.", flush=True)

    res_path = OUT_DIR / "phase2_ablation_results.json"
    if res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
        print(f"Resuming existing Phase 2 results ({list(results.get('runs', {}).keys())})", flush=True)
    else:
        results = {
            "gpu": gpu_name,
            "date": time.strftime("%Y-%m-%d"),
            "base_model": "tencent/WePocketModel1.0-2B",
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "runs": {},
        }

    # 1) Untuned base reference with identical SFT prompt
    if "base_untuned" not in results["runs"]:
        rt_base = load_wepm_runtime(quantize_4bit=False)
        results["runs"]["base_untuned"] = {
            "variant": "base_untuned",
            "trainable_params": 0,
            "train_seconds": 0.0,
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (2**30), 3),
            "eval": evaluate_model(rt_base, rt_base.model, val_rows, gt_extents_map, tag="base_untuned"),
        }
        del rt_base
        gc.collect()
        torch.cuda.empty_cache()
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2) Fair 4-Way Adapter Ablation
    for variant in ["lora", "qlora", "dora", "rslora"]:
        if variant in results["runs"]:
            print(f"Skipping already-completed variant: {variant}", flush=True)
            continue
        results["runs"][variant] = train_and_eval_variant(
            variant, train_rows, val_rows, gt_extents_map, epochs=2, grad_accum=8, lr=1.5e-4
        )
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    results["total_wall_seconds"] = round(time.monotonic() - t_all, 1)
    res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PHASE 2 ABLATION COMPLETE ===", flush=True)
    for k, v in results["runs"].items():
        ov = v["eval"]["overall"]
        s10 = v["eval"]["simready_10"]
        print(
            f"  {k:14s} | VRAM={v.get('peak_vram_gib',0):5.2f}G | train={v.get('train_seconds',0):6.1f}s | "
            f"Overall: syn={ov['syntax_pass_rate']*100:5.1f}% glb={ov['glb_build_pass_rate']*100:5.1f}% R={ov['mean_reward']:.3f} | "
            f"Sim10: glb={s10['glb_build_pass_rate']*100:5.1f}% R={s10['mean_reward']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
