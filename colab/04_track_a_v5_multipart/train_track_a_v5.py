"""Track A v5 Dual-Model Colab Pro Training Pipeline (Option 1 — Geometry-First Multi-Part 3D).

Trains BOTH Track A v5 specialist models sequentially on ONE Colab Pro A100 (40GB) / L4 (24GB) session
(~11–16 Compute Units total) with crash-safe BF16 LoRA adapter syncing to Google Drive after EACH stage:

  Stage A: `Pocket3D-Coder-7B-v5` (Qwen/Qwen2.5-Coder-7B-Instruct, rsLoRA r=32, alpha=64)
           - Trained on ~2,000+ Blender-verified, 0mm-gap connected multi-part p3d_kit+sand3d examples
             (Blueprint->Code, Direct EN/TH Prompt->Code, and Connectivity/Orientation/Proportion/API Repair Pairs)
           - Assistant-only loss masking, BF16 on A100 (or 4-bit NF4 QLoRA fallback on L4 24GB)
           - Syncs `pocket3d_coder_7b_v5_adapter.zip` (~160 MB) immediately to Google Drive!

  Stage B: `Pocket3D-Architect-4B-v5` (tencent/WePocketModel1.0-4B, rsLoRA r=32, alpha=64)
           - Trained on ~1,300+ multimodal (Image + EN/TH Prompt) -> Blender-measured Blueprint JSON
             + Strict Non-Sycophantic 4-Point Visual Audit (PASS vs FIX) pairs
           - Syncs `pocket3d_architect_4b_v5_adapter.zip` (~110 MB) immediately to Google Drive!

Usage (in Colab Pro):
  python -u /content/drive/MyDrive/Pocket3D_TrackA_v5/train_track_a_v5.py [--smoke-test] [--only coder|architect|both]
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

DRIVE_DIR = Path("/content/drive/MyDrive/Pocket3D_TrackA_v5")
WORK_DIR = Path("/content/track_a_v5_work")
DATA_DIR = WORK_DIR / "dataset"
OUT_DIR = WORK_DIR / "out"
REPO_DIR = Path("/content/WePocketModel")
WEPM_MODEL_DIR = Path("/content/WePocketModel1.0-4B")
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def bootstrap() -> None:
    missing = [p for p in ("peft", "accelerate", "safetensors", "huggingface_hub") if importlib.util.find_spec(p) is None]
    if missing:
        _sh("pip install -q --upgrade transformers peft accelerate safetensors huggingface_hub pillow")
    if not REPO_DIR.exists():
        _sh(f"git clone --depth 1 https://github.com/Tencent/WePocketModel.git {REPO_DIR}")
    rp = REPO_DIR / "inference" / "runtime.py"
    if rp.is_file():
        rs = rp.read_text(encoding="utf-8")
        if "features.to(self.dtype)" in rs:
            rs = rs.replace(
                "embeddings[0, mask, :] = features.to(self.dtype)",
                "embeddings[0, mask, :] = features.to(embeddings.dtype)",
            )
            rs = rs.replace(
                "embeddings[:, -1, :] = self.slots[slot_role]",
                "embeddings[:, -1, :] = self.slots[slot_role].to(embeddings.dtype)",
            )
            rp.write_text(rs, encoding="utf-8")


bootstrap()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

transformers.utils.logging.set_verbosity_error()


def check_gpu(require_bf16: bool = True) -> tuple[str, float, bool]:
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected! Select A100, L4, or T4 in Colab.")
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"[GPU] {name} | VRAM={vram_gb:.1f} GB | BF16={bf16_ok}", flush=True)
    if require_bf16 and not bf16_ok:
        raise RuntimeError(f"GPU {name} lacks native BF16 support (required for Architect-4B). Use A100 or L4, or pass --only coder for T4 FP16 QLoRA.")
    return name, vram_gb, bf16_ok


def unpack_dataset(zip_path: Path) -> Path:
    if (DATA_DIR / "coder_7b_sft.jsonl").is_file() and (DATA_DIR / "architect_4b_sft.jsonl").is_file():
        print(f"[Data] Already unpacked at {DATA_DIR}", flush=True)
        return DATA_DIR
    if not zip_path.is_file():
        raise FileNotFoundError(f"Dataset zip not found at {zip_path}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Data] Unpacking {zip_path} ({zip_path.stat().st_size/1e6:.1f} MB)...", flush=True)
    _sh(f'unzip -q -o "{zip_path}" -d "{DATA_DIR}"')
    # Handle nested folder if zip contained top-level dir
    if not (DATA_DIR / "coder_7b_sft.jsonl").is_file():
        for sub in DATA_DIR.iterdir():
            if sub.is_dir() and (sub / "coder_7b_sft.jsonl").is_file():
                return sub
    return DATA_DIR


def sync_file_to_drive(src: Path, dst_name: str | None = None) -> None:
    if not Path("/content/drive/MyDrive").is_dir():
        print(f"  [WARN] Drive not mounted; skipping sync for {src.name}", flush=True)
        return
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    dst = DRIVE_DIR / (dst_name or src.name)
    tmp = DRIVE_DIR / f".tmp_{dst.name}"
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    print(f"  [DRIVE SYNC OK] {dst} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)


def pack_bf16_adapter_and_sync(adapter_dir: Path, zip_stem: str) -> Path:
    stage = WORK_DIR / "stage_pack" / zip_stem
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    for f in adapter_dir.iterdir():
        if f.name == "adapter_model.safetensors":
            sd = load_file(str(f))
            save_file({k: v.to(torch.bfloat16) for k, v in sd.items()}, str(stage / f.name))
        elif f.is_file():
            shutil.copy2(f, stage / f.name)
    zp = WORK_DIR / "stage_pack" / f"{zip_stem}.zip"
    zp.unlink(missing_ok=True)
    subprocess.run(["zip", "-rq", str(zp), zip_stem], cwd=str(WORK_DIR / "stage_pack"), check=True)
    sync_file_to_drive(zp)
    return zp


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.06, min_ratio: float = 0.08) -> float:
    warm = max(1, int(total_steps * warmup_ratio))
    if step < warm:
        return base_lr * (step + 1) / warm
    prog = (step - warm) / max(1, total_steps - warm)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


COMPACT_CODER_SYSTEM = """You are Pocket3D-Coder-v5, an expert multi-part 3D CAD engineer using `sand3d as s3d` and `p3d_kit as pk` (units: mm).
Coordinate frame: +Z=UP, -Y=FRONT (camera), +X=RIGHT. Bottom rests at Z=0. ZERO floating/detached parts (every part must physically mate >=1mm).
API:
- pk.dome(name, r, half="top"|"bottom", start_deg=0, end_deg=90, segs=64)  # centered at (0,0,0); NEVER place at z=+r/-r!
- pk.spherical_patch(name, r, lat_min, lat_max, lon_min, lon_max, thickness=1.6)  # lon=0 is FRONT -Y
- pk.torus(name, major_r, minor_r, axis="z"|"x"|"y")
- pk.revolve(name, profile_rz, segs=64, cap_ends=True)  # 2D (radius, z) points
- pk.tube_path(name, points_xyz, radius, segs=20, subdiv=6)  # 3D (x, y, z) points
- pk.bevel_box(name, w, d, h, bevel=4.0, center_z=False)
- pk.bevel_cyl(name, r, h, bevel=2.0, center_z=False)
- pk.rounded_ring(name, outer_r, inner_r, h, bevel=0.8, center_z=False)
- pk.pbr(obj, preset, color="#rrggbb")  # glossy_plastic, satin_plastic, matte_plastic, matte_rubber, anodized_metal, brushed_steel, chrome, brass, glass, tinted_glass, ceramic, wood_oak, wood_walnut, leather, fabric, emissive
- pk.place(obj, x=0, y=0, z=0, rx=0, ry=0, rz=0)  # rx=90 points Z-cylinders FRONT (-Y); ry=90 aligns along X
- pk.group(name, *parts)
Define uppercase parametric constants, implement `def build():` returning one `pk.group(...)` (or `s3d.assembly(...)`), do NOT call `build()` at module bottom. Output ONLY one ```python ... ``` block."""


# ===========================================================================
# STAGE A: Pocket3D-Coder-7B-v5 (Qwen/Qwen2.5-Coder-7B-Instruct rsLoRA r=32)
# ===========================================================================
def _compact_blueprint_json_in_prompt(txt: str) -> str:
    def _rep(m: re.Match) -> str:
        try:
            obj = json.loads(m.group(1))
            return "```json\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n```"
        except Exception:
            return m.group(0)
    return re.sub(r"```json\s*\n(.*?)```", _rep, txt, flags=re.DOTALL)


def train_coder_7b(ds_dir: Path, vram_gb: float, bf16_ok: bool, *, epochs: int = 2, smoke_test: bool = False, resume_zip: Path | None = None) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("STAGE A: Training Pocket3D-Coder-7B-v5 (Qwen2.5-Coder-7B-Instruct rsLoRA r=32)", flush=True)
    print("=" * 72, flush=True)
    t0 = time.monotonic()

    rows = [json.loads(l) for l in (ds_dir / "coder_7b_sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)
    if smoke_test:
        rows = rows[:24]
        epochs = 1
    elif vram_gb < 18.0:
        # On T4 (15GB), keep 100% of p3d_kit 31 archetypes + 100% of repair pairs + 260 diverse sand3d examples
        keep, s3d_cnt = [], 0
        for r in rows:
            if r.get("task") == "sand3d_blueprint_to_code":
                if s3d_cnt < 260:
                    keep.append(r)
                    s3d_cnt += 1
            else:
                keep.append(r)
        rows = keep
    print(f"[Coder-7B] Loaded {len(rows)} SFT examples | epochs={epochs}", flush=True)

    model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    use_4bit = vram_gb < 32.0
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
    load_kwargs: dict[str, Any] = {"torch_dtype": compute_dtype, "device_map": "auto"}
    if use_4bit:
        if importlib.util.find_spec("bitsandbytes") is None:
            _sh("pip install -q bitsandbytes")
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True
        )
        print(f"[Coder-7B] Using 4-bit NF4 QLoRA ({compute_dtype}, VRAM={vram_gb:.1f} GB)", flush=True)
    else:
        print("[Coder-7B] Using native BF16 LoRA on A100 (>= 32 GB VRAM)", flush=True)

    base = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    base.config.use_cache = False
    if use_4bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base.gradient_checkpointing_enable()

    resume_step = 0
    if resume_zip and resume_zip.is_file():
        from peft import PeftModel
        res_dir = WORK_DIR / "resume_coder"
        if res_dir.exists():
            shutil.rmtree(res_dir)
        res_dir.mkdir(parents=True, exist_ok=True)
        _sh(f'unzip -q -o "{resume_zip}" -d "{res_dir}"')
        ad_sub = next((p for p in res_dir.rglob("adapter_config.json")), None)
        if ad_sub is not None:
            model = PeftModel.from_pretrained(base, str(ad_sub.parent), is_trainable=True)
            st_f = DRIVE_DIR / "coder_7b_ckpt_state.json"
            if st_f.is_file():
                resume_step = int(json.loads(st_f.read_text()).get("step", 0))
            print(f"[Coder-7B] RESUMED adapter from {resume_zip.name} (completed step={resume_step})", flush=True)
        else:
            resume_zip = None
    if not (resume_zip and resume_zip.is_file()):
        lcfg = LoraConfig(
            r=32,
            lora_alpha=64,
            use_rslora=True,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lcfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # Pre-tokenize with compact system prompt + compact Blueprint JSON + strict assistant-only loss masking!
    max_len = 2850 if use_4bit else 3600
    encoded: list[tuple[list[int], list[int]]] = []
    skipped = 0
    for r in rows:
        msgs = [dict(m) for m in r["messages"]]
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = COMPACT_CODER_SYSTEM
        if len(msgs) >= 2 and msgs[1].get("role") == "user":
            msgs[1]["content"] = _compact_blueprint_json_in_prompt(msgs[1]["content"])
        prompt_msgs = msgs[:-1]
        full_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_str = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        f_ids = tok.encode(full_str, add_special_tokens=False)
        if len(f_ids) <= len(p_ids) + 4 or len(f_ids) > max_len:
            skipped += 1
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        encoded.append((f_ids, labels))
    print(f"[Coder-7B] Tokenized {len(encoded)} examples (skipped {skipped} > {max_len} tok)", flush=True)
    if len(encoded) < 10:
        raise RuntimeError(f"Too few tokenized examples ({len(encoded)}) — aborting before saving empty adapter!")

    grad_accum = 4 if smoke_test else 16
    total_updates = max(1, (len(encoded) * epochs) // grad_accum)
    base_lr = 1.4e-4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=0.01)
    use_scaler = not bf16_ok
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    opt.zero_grad(set_to_none=True)
    upd = 0
    micro = 0
    loss_acc = 0.0
    loss_log: list[dict[str, Any]] = []

    oom_skips = 0
    seen_micro = 0
    skip_micros = resume_step * grad_accum
    for ep in range(1, epochs + 1):
        rng.shuffle(encoded)
        for i, (ids, lbs) in enumerate(encoded, 1):
            seen_micro += 1
            if seen_micro <= skip_micros:
                if seen_micro == skip_micros:
                    upd = resume_step
                    print(f"  [Coder-7B] Fast-forwarded {skip_micros} examples -> resuming at step {upd+1}/{total_updates}", flush=True)
                continue
            try:
                inp_t = torch.tensor([ids], dtype=torch.long, device="cuda")
                lbl_t = torch.tensor([lbs], dtype=torch.long, device="cuda")
                with torch.amp.autocast("cuda", dtype=compute_dtype):
                    out = model(input_ids=inp_t, labels=lbl_t)
                    loss = out.loss / grad_accum
                if not torch.isfinite(loss):
                    oom_skips += 1
                    continue
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                loss_acc += float(out.loss.detach().item())
                micro += 1
            except torch.cuda.OutOfMemoryError:
                oom_skips += 1
                torch.cuda.empty_cache()
                continue

            if micro % grad_accum == 0 or (ep == epochs and i == len(encoded)):
                lr = cosine_lr(upd, total_updates, base_lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                upd += 1
                avg_l = loss_acc / max(1, (grad_accum if micro % grad_accum == 0 else micro % grad_accum))
                loss_acc = 0.0
                if upd == 1 or upd % 10 == 0 or upd == total_updates:
                    el = time.monotonic() - t0
                    print(f"  [Coder-7B] ep={ep}/{epochs} step={upd}/{total_updates} loss={avg_l:.4f} lr={lr:.2e} oom_skips={oom_skips} ({el/60:.1f}m)", flush=True)
                    loss_log.append({"epoch": ep, "step": upd, "loss": round(avg_l, 4), "lr": round(lr, 7), "elapsed_s": round(el, 1)})
                # Crash-safe Drive checkpoint every 25 optimizer steps!
                if not smoke_test and upd % 25 == 0 and upd < total_updates:
                    ck_dir = OUT_DIR / "pocket3d_coder_7b_v5_latest_ckpt"
                    ck_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(ck_dir))
                    pack_bf16_adapter_and_sync(ck_dir, "pocket3d_coder_7b_v5_latest_ckpt")
                    st_f = OUT_DIR / "coder_7b_ckpt_state.json"
                    st_f.write_text(json.dumps({"step": upd, "epoch": ep, "loss": round(avg_l, 4)}, indent=2), encoding="utf-8")
                    sync_file_to_drive(st_f)

        if ep < epochs and not smoke_test:
            ep_dir = OUT_DIR / f"pocket3d_coder_7b_v5_ep{ep}_adapter"
            ep_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ep_dir))
            pack_bf16_adapter_and_sync(ep_dir, f"pocket3d_coder_7b_v5_ep{ep}_adapter")

    save_dir = OUT_DIR / "pocket3d_coder_7b_v5_adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(save_dir))
    pack_bf16_adapter_and_sync(save_dir, "pocket3d_coder_7b_v5_adapter")

    elapsed = round(time.monotonic() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    summary = {
        "model": model_id,
        "examples_used": len(encoded),
        "epochs": epochs,
        "optimizer_steps": upd,
        "final_loss": loss_log[-1]["loss"] if loss_log else None,
        "peak_vram_gb": peak_gb,
        "elapsed_seconds": elapsed,
        "loss_curve": loss_log,
    }
    print(f"[Coder-7B DONE] {elapsed/60:.1f}m | peak_vram={peak_gb} GB | final_loss={summary['final_loss']}", flush=True)

    del opt, model, base, encoded
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return summary


# ===========================================================================
# STAGE B: Pocket3D-Architect-4B-v5 (tencent/WePocketModel1.0-4B rsLoRA r=32)
# ===========================================================================
def train_architect_4b(ds_dir: Path, *, epochs: int = 2, smoke_test: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("STAGE B: Training Pocket3D-Architect-4B-v5 (WePocketModel1.0-4B rsLoRA r=32)", flush=True)
    print("=" * 72, flush=True)
    t0 = time.monotonic()

    if not (WEPM_MODEL_DIR / "config.json").is_file():
        print("[Architect-4B] Downloading tencent/WePocketModel1.0-4B...", flush=True)
        snapshot_download("tencent/WePocketModel1.0-4B", local_dir=str(WEPM_MODEL_DIR))

    sys.path.insert(0, str(REPO_DIR))
    sys.path.insert(0, str(REPO_DIR / "inference"))
    from runtime import UniModelTransformers

    rows = [json.loads(l) for l in (ds_dir / "architect_4b_sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)
    if smoke_test:
        rows = rows[:20]
        epochs = 1
    print(f"[Architect-4B] Loaded {len(rows)} multimodal SFT examples | epochs={epochs}", flush=True)

    rt = UniModelTransformers(WEPM_MODEL_DIR, device="cuda")
    rt.model.to(dtype=torch.bfloat16)
    rt.mgvb.to(dtype=torch.bfloat16).requires_grad_(False).eval()
    rt.dtype = torch.bfloat16
    rt.slots = {k: v.to(device="cuda", dtype=torch.bfloat16) for k, v in rt.slots.items()}
    rt.head = rt.head.to(device="cuda", dtype=torch.bfloat16)
    rt.decision_head = rt.decision_head.to(device="cuda", dtype=torch.bfloat16)
    rt.model.requires_grad_(False)
    rt.model.model.visual.eval()

    lcfg = LoraConfig(
        r=32,
        lora_alpha=64,
        use_rslora=True,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    rt.model.model.language_model = get_peft_model(rt.model.model.language_model, lcfg)
    rt.model.model.language_model.gradient_checkpointing_enable()
    rt.model.model.language_model.print_trainable_parameters()

    tok = rt.processor.tokenizer
    eos = rt.config.get("eos_token_id") or tok.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]

    def _wepm_loss(row: dict[str, Any]) -> torch.Tensor | None:
        img_p = ds_dir / row["image"]
        if not img_p.is_file():
            return None
        content = [{"type": "image", "path": img_p}, {"type": "text", "text": row["prompt"]}]
        with torch.no_grad():
            ids, emb, pos, _ = rt._prepare_inputs(content, task="generate")
        emb = emb.to(dtype=torch.bfloat16)
        ans = tok.encode(row["response"], add_special_tokens=False)
        if not ans or ans[-1] != eos:
            ans.append(eos)
        if len(ans) > 1250 or len(ans) + ids.shape[1] > 2600:
            return None
        tgt = torch.tensor([ans], device="cuda", dtype=torch.long)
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

    grad_accum = 4 if smoke_test else 16
    total_updates = max(1, (len(rows) * epochs) // grad_accum)
    base_lr = 1.5e-4
    trainable = [p for p in rt.model.model.language_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=base_lr, weight_decay=0.01)

    rt.model.model.language_model.train()
    opt.zero_grad(set_to_none=True)
    upd = 0
    micro = 0
    skipped = 0
    loss_acc = 0.0
    loss_log: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        rng.shuffle(rows)
        for i, row in enumerate(rows, 1):
            loss = _wepm_loss(row)
            if loss is None or not torch.isfinite(loss):
                skipped += 1
                continue
            (loss / grad_accum).backward()
            loss_acc += float(loss.detach().item())
            micro += 1

            if micro % grad_accum == 0 or (ep == epochs and i == len(rows)):
                lr = cosine_lr(upd, total_updates, base_lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                upd += 1
                denom = grad_accum if micro % grad_accum == 0 else max(1, micro % grad_accum)
                avg_l = loss_acc / denom
                loss_acc = 0.0
                if upd == 1 or upd % 10 == 0 or upd == total_updates:
                    el = time.monotonic() - t0
                    print(f"  [Architect-4B] ep={ep}/{epochs} step={upd}/{total_updates} loss={avg_l:.4f} lr={lr:.2e} ({el/60:.1f}m)", flush=True)
                    loss_log.append({"epoch": ep, "step": upd, "loss": round(avg_l, 4), "lr": round(lr, 7), "elapsed_s": round(el, 1)})

    save_dir = OUT_DIR / "pocket3d_architect_4b_v5_adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    rt.model.model.language_model.save_pretrained(str(save_dir))
    pack_bf16_adapter_and_sync(save_dir, "pocket3d_architect_4b_v5_adapter")

    elapsed = round(time.monotonic() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    summary = {
        "model": "tencent/WePocketModel1.0-4B",
        "examples_seen": len(rows) * epochs - skipped,
        "skipped": skipped,
        "epochs": epochs,
        "optimizer_steps": upd,
        "final_loss": loss_log[-1]["loss"] if loss_log else None,
        "peak_vram_gb": peak_gb,
        "elapsed_seconds": elapsed,
        "loss_curve": loss_log,
    }
    print(f"[Architect-4B DONE] {elapsed/60:.1f}m | peak_vram={peak_gb} GB | final_loss={summary['final_loss']}", flush=True)

    del opt, rt
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=DRIVE_DIR / "track_a_v5_dataset.zip")
    ap.add_argument("--only", choices=["both", "coder", "architect"], default="both")
    ap.add_argument("--epochs-coder", type=int, default=2)
    ap.add_argument("--epochs-arch", type=int, default=2)
    ap.add_argument("--resume-coder", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_all = time.monotonic()
    gpu_name, vram_gb, bf16_ok = check_gpu(require_bf16=(args.only != "coder"))
    ds_dir = unpack_dataset(args.zip)

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "bf16": bf16_ok,
        "smoke_test": args.smoke_test,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if args.only in ("both", "coder"):
        report["coder_7b"] = train_coder_7b(ds_dir, vram_gb, bf16_ok, epochs=args.epochs_coder, smoke_test=args.smoke_test, resume_zip=args.resume_coder)
    if args.only in ("both", "architect"):
        report["architect_4b"] = train_architect_4b(ds_dir, epochs=args.epochs_arch, smoke_test=args.smoke_test)

    report["total_minutes"] = round((time.monotonic() - t_all) / 60.0, 2)
    rep_path = OUT_DIR / "track_a_v5_train_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    sync_file_to_drive(rep_path)
    print("\n=== ALL TRACK A v5 TRAINING COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
