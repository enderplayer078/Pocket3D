"""E36 Colab Pro Multimodal Vision LoRA Trainer: `WePM-4B-3D-Critic` (rsLoRA r=16 on WePocketModel1.0-4B).

Trains `tencent/WePocketModel1.0-4B` natively on real Blender Cycles AgX renders `(image, prompt) -> JSON critique`
to predict calibrated 3D quality scores, defect taxonomy (`F13/F22/F28/flat/clay/clean`), and closed-loop repair actions.

Supports BOTH L4/A100 (native BF16) and T4 (4-bit NF4 QLoRA + FP16 compute) automatically!
Exports a clean BF16 PEFT adapter zip (`/content/e36_wepm4b_3d_critic_bf16.zip`) compatible 1-to-1 with
`src/local_vlm/merge_lora_to_mlx.py` (including WiSE-FT lambda interpolation on Apple Silicon M4!).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HOME", "/content/hf_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

WORK_DIR = Path("/content/e36_critic")
BUNDLE_DIR = WORK_DIR / "bundle"
OUT_DIR = WORK_DIR / "out"
REPO_DIR = Path("/content/WePocketModel")
MODEL_DIR = Path("/content/WePocketModel1.0-4B")
ZIP_OUT = Path("/content/e36_wepm4b_3d_critic_bf16.zip")


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def bootstrap(need_bnb: bool) -> bool:
    pkgs = ["peft", "accelerate", "safetensors", "huggingface_hub", "pillow"]
    missing = [p for p in pkgs if importlib.util.find_spec(p) is None]
    need_tf_upgrade = False
    try:
        from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
    except Exception:
        need_tf_upgrade = True
    if need_tf_upgrade:
        missing.append("transformers")
    if missing:
        sh("pip install -q --upgrade " + " ".join(missing))
    bnb_ok = False
    if need_bnb:
        try:
            if importlib.util.find_spec("bitsandbytes") is None:
                subprocess.run("pip install -q --upgrade bitsandbytes", shell=True, check=True)
            import bitsandbytes  # noqa: F401
            bnb_ok = True
        except Exception as exc:
            print(f"[E36] bitsandbytes unavailable ({exc}); will use pure FP16 + gradient checkpointing!", flush=True)
            bnb_ok = False
    if not REPO_DIR.is_dir():
        sh(f"git clone --depth 1 https://github.com/Tencent/WePocketModel.git {REPO_DIR}")
    rp = REPO_DIR / "inference" / "runtime.py"
    if rp.is_file():
        rs = rp.read_text(encoding="utf-8")
        if "features.to(self.dtype)" in rs:
            rs = rs.replace("embeddings[0, mask, :] = features.to(self.dtype)", "embeddings[0, mask, :] = features.to(embeddings.dtype)")
            rs = rs.replace("embeddings[:, -1, :] = self.slots[slot_role]", "embeddings[:, -1, :] = self.slots[slot_role].to(embeddings.dtype)")
            rp.write_text(rs, encoding="utf-8")
    if not (MODEL_DIR / "config.json").is_file():
        from huggingface_hub import snapshot_download
        print("[E36] Downloading tencent/WePocketModel1.0-4B...", flush=True)
        snapshot_download("tencent/WePocketModel1.0-4B", local_dir=str(MODEL_DIR))
    return bnb_ok


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=Path("/content/e36_critic_bundle.zip"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--img-size", type=int, default=336)
    args = ap.parse_args()

    t_all = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (BUNDLE_DIR / "data" / "train.jsonl").is_file():
        BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
        sh(f'unzip -q -o "{args.bundle}" -d "{BUNDLE_DIR}"')

    import logging
    import torch
    import torch.nn.functional as F
    from PIL import Image

    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    cap_major = torch.cuda.get_device_capability(0)[0]
    # CRITICAL: Tesla T4 (SM 7.5) emulates BF16 in slow software; use native TensorCore FP16 on SM < 8!
    bf16_native = bool(cap_major >= 8 and torch.cuda.is_bf16_supported())
    use_qlora = vram_gb < 19.0  # Use 4-bit NF4 QLoRA on 15-16 GB T4; pure BF16 rsLoRA on L4/A100!
    compute_dtype = torch.bfloat16 if bf16_native else torch.float16
    print(
        f"=== E36 WePM-4B-3D-Critic Multimodal Vision LoRA ===\n"
        f"GPU={gpu_name} ({vram_gb} GB, SM{cap_major}) bf16_native={bf16_native} req_qlora={use_qlora} dtype={compute_dtype} img={args.img_size}px",
        flush=True,
    )

    bnb_ok = bootstrap(need_bnb=use_qlora)
    if use_qlora and not bnb_ok:
        use_qlora = False
    if str(REPO_DIR / "inference") not in sys.path:
        sys.path.insert(0, str(REPO_DIR / "inference"))

    import transformers
    transformers.utils.logging.set_verbosity_error()
    logging.getLogger("transformers").setLevel(logging.ERROR)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from runtime import UniModelTransformers, WePMCheckpoint
    from safetensors.torch import load_file, save_file
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    t_load0 = time.time()
    if use_qlora:
        try:
            rt = UniModelTransformers(MODEL_DIR, device="cpu")
            del rt.model
            gc.collect()
            torch.cuda.empty_cache()
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
                llm_int8_skip_modules=["visual", "lm_head"],
            )
            ckpt = WePMCheckpoint(MODEL_DIR)
            with ckpt.backbone_directory() as backbone_dir:
                rt.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    backbone_dir,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    dtype=compute_dtype,
                    attn_implementation="sdpa",
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                )
            rt.model = prepare_model_for_kbit_training(rt.model, use_gradient_checkpointing=True)
            rt.model.get_input_embeddings().to(dtype=compute_dtype)
            rt.device = torch.device("cuda")
            rt.mgvb.to(device="cuda")
        except Exception as exc:
            print(f"[E36] 4-bit QLoRA init failed ({exc}); falling back to native {compute_dtype} + grad checkpointing!", flush=True)
            use_qlora = False
            gc.collect()
            torch.cuda.empty_cache()
            rt = UniModelTransformers(MODEL_DIR, device="cuda")
            rt.model.to(dtype=compute_dtype)
    else:
        rt = UniModelTransformers(MODEL_DIR, device="cuda")
        rt.model.to(dtype=compute_dtype)

    rt.mgvb.to(dtype=compute_dtype).requires_grad_(False).eval()
    rt.dtype = compute_dtype
    rt.slots = {k: v.to(device="cuda", dtype=compute_dtype) for k, v in rt.slots.items()}
    rt.head = rt.head.to(device="cuda", dtype=compute_dtype)
    rt.decision_head = rt.decision_head.to(device="cuda", dtype=compute_dtype)
    rt.model.requires_grad_(False)
    rt.model.model.visual.eval()

    # Attach rsLoRA on ALL language_model layers (1-to-1 compatible with merge_lora_to_mlx.py!)
    targets = [
        n for n, m in rt.model.named_modules()
        if n.startswith("model.language_model.layers.") and isinstance(m, torch.nn.Linear)
    ]
    lcfg = LoraConfig(
        r=int(args.rank),
        lora_alpha=int(args.rank) * 2,
        lora_dropout=0.05,
        bias="none",
        use_rslora=True,
        target_modules=targets,
    )
    peft_model = get_peft_model(rt.model, lcfg)
    rt.model = peft_model.get_base_model()
    if not use_qlora:
        rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in peft_model.parameters())
    print(f"[E36] Attached rsLoRA r={args.rank} across {len(targets)} linear layers: trainable={trainable/1e6:.2f}M / {total_p/1e6:.1f}M in {time.time()-t_load0:.1f}s", flush=True)

    train_rows = load_jsonl(BUNDLE_DIR / "data" / "train.jsonl")
    eval_rows = load_jsonl(BUNDLE_DIR / "data" / "eval.jsonl")
    print(f"[E36] Loaded train={len(train_rows)}, held-out eval={len(eval_rows)}", flush=True)

    tok = rt.processor.tokenizer
    eos_id = rt.config.get("eos_token_id") or tok.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0]

    # Pre-resize all unique images to args.img_size & cache FROZEN vision-encoder embeddings ONCE in High-RAM!
    # Vision tower is 100% frozen -> eliminates redundant ViT passes across all epochs and frees ~1.5 GB T4 VRAM.
    t_vis0 = time.time()
    rsz_dir = WORK_DIR / f"img_{args.img_size}"
    rsz_dir.mkdir(parents=True, exist_ok=True)
    vis_cache: dict[tuple[str, str], tuple[int, torch.Tensor, torch.Tensor]] = {}
    unique_pairs = []
    seen_keys = set()
    for row in train_rows + eval_rows:
        key = (row["image_rel"], row["prompt"])
        if key not in seen_keys:
            seen_keys.add(key)
            unique_pairs.append(key)

    print(f"[E36] Pre-caching frozen vision embeddings for {len(unique_pairs)} unique renders @ {args.img_size}px...", flush=True)
    for vi, (img_rel, prompt_txt) in enumerate(unique_pairs, 1):
        src_p = BUNDLE_DIR / img_rel
        dst_p = rsz_dir / Path(img_rel).name
        if not dst_p.is_file():
            im = Image.open(src_p).convert("RGB")
            im.thumbnail((args.img_size, args.img_size), Image.Resampling.LANCZOS)
            im.save(dst_p, format="JPEG", quality=92)
        content = [{"type": "image", "path": dst_p}, {"type": "text", "text": prompt_txt}]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=compute_dtype):
            ids, emb, pos, _ = rt._prepare_inputs(content, task="generate")
        vis_cache[(img_rel, prompt_txt)] = (
            int(ids.shape[1]),
            emb.detach().to(device="cpu", dtype=compute_dtype),
            pos.detach().to(device="cpu"),
        )
        if vi % 50 == 0 or vi == len(unique_pairs):
            print(f"  [VisCache] {vi}/{len(unique_pairs)} cached (seq_len={ids.shape[1]}, {time.time()-t_vis0:.1f}s)", flush=True)

    # Offload frozen vision tower + MGVB to CPU now that all vision embeddings are cached!
    rt.model.model.visual.to("cpu")
    rt.mgvb.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[E36] Frozen vision cache complete in {time.time()-t_vis0:.1f}s; offloaded visual tower to CPU.", flush=True)

    def compute_vision_sft_loss(row: dict[str, Any]) -> torch.Tensor | None:
        prompt_len, emb_cpu, pos_cpu = vis_cache[(row["image_rel"], row["prompt"])]
        emb = emb_cpu.to(device="cuda", dtype=compute_dtype)
        pos = pos_cpu.to(device="cuda")
        ans_str = json.dumps(row["target"], ensure_ascii=False)
        ans = tok.encode(ans_str, add_special_tokens=False)
        if not ans or ans[-1] != eos_id:
            ans.append(eos_id)
        if len(ans) + prompt_len > 1024:
            return None

        tgt = torch.tensor([ans], device="cuda", dtype=torch.long)
        base = rt.model
        ans_emb = base.get_input_embeddings()(tgt).to(dtype=compute_dtype)
        start = int(pos[1:].max()) + 1
        cont = torch.arange(len(ans), device="cuda").view(1, 1, -1).expand(4, 1, -1).clone() + start
        cont[0] = torch.arange(prompt_len, prompt_len + len(ans), device="cuda")

        full_emb = torch.cat((emb, ans_emb), dim=1).detach().requires_grad_(True)
        full_pos = torch.cat((pos, cont), dim=-1)
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            hidden = base.model.language_model(
                inputs_embeds=full_emb, position_ids=full_pos, use_cache=False, return_dict=True
            ).last_hidden_state
        h_slice = hidden[:, prompt_len - 1 : -1].to(dtype=base.lm_head.weight.dtype)
        logits = base.lm_head(h_slice).float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))

    @torch.no_grad()
    def eval_loss_mean(rows: list[dict[str, Any]]) -> float:
        peft_model.eval()
        losses = []
        for r in rows:
            l = compute_vision_sft_loss(r)
            if l is not None and math.isfinite(float(l.item())):
                losses.append(float(l.item()))
        peft_model.train()
        return round(sum(losses) / max(len(losses), 1), 4)

    base_val_loss = eval_loss_mean(eval_rows)
    print(f"[E36] Epoch 0 (Untrained Base WePM-4B) Held-Out Eval Loss = {base_val_loss:.4f}", flush=True)

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(train_rows) * args.epochs) // args.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=args.lr * 0.1)

    history: list[dict[str, Any]] = [{"epoch": 0, "train_loss": None, "eval_loss": base_val_loss}]
    best_val = base_val_loss
    best_dir = OUT_DIR / "e36_wepm4b_3d_critic_best"
    rng = random.Random(42)
    torch.cuda.reset_peak_memory_stats()

    def pack_best_zip() -> None:
        stage = OUT_DIR / "bf16_pack"
        ad_stage = stage / "e36_wepm4b_3d_critic_bf16"
        if stage.exists():
            shutil.rmtree(stage)
        ad_stage.mkdir(parents=True, exist_ok=True)
        for fp in best_dir.iterdir():
            if fp.name == "adapter_model.safetensors":
                sd = load_file(str(fp))
                save_file({k: v.to(torch.bfloat16) for k, v in sd.items()}, str(ad_stage / fp.name))
            elif fp.is_file():
                shutil.copy2(fp, ad_stage / fp.name)
        report = {
            "experiment": "E36_wepm4b_3d_visual_critic_lora",
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "use_qlora_4bit": use_qlora,
            "compute_dtype": str(compute_dtype),
            "img_size_px": int(args.img_size),
            "rank": int(args.rank),
            "alpha": int(args.rank) * 2,
            "use_rslora": True,
            "epochs": int(args.epochs),
            "lr": float(args.lr),
            "trainable_params": int(trainable),
            "total_params": int(total_p),
            "base_eval_loss": base_val_loss,
            "best_eval_loss": best_val,
            "eval_loss_reduction_pct": round((1.0 - best_val / max(base_val_loss, 1e-6)) * 100.0, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
            "total_seconds": round(time.time() - t_all, 1),
            "history": history,
        }
        (stage / "e36_colab_train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp_z = ZIP_OUT.with_suffix(".zip.tmp")
        tmp_z.unlink(missing_ok=True)
        subprocess.run(["zip", "-rq", str(tmp_z), "."], cwd=str(stage), check=True)
        os.replace(tmp_z, ZIP_OUT)

    peft_model.train()
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        order = list(train_rows)
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        ep_losses: list[float] = []
        acc = 0
        for idx, row in enumerate(order, 1):
            loss = compute_vision_sft_loss(row)
            if loss is None or not math.isfinite(float(loss.item())):
                continue
            (loss / args.grad_accum).backward()
            ep_losses.append(float(loss.item()))
            acc += 1
            if acc >= args.grad_accum or idx == len(order):
                torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                acc = 0
            if idx % 20 == 0 or idx == len(order):
                win = ep_losses[-20:]
                sps = (time.time() - t_ep) / max(idx, 1)
                print(f"  [Ep {ep}/{args.epochs}] step {idx}/{len(order)} loss={sum(win)/max(len(win),1):.4f} ({sps:.2f}s/step)", flush=True)

        tr_mean = round(sum(ep_losses) / max(len(ep_losses), 1), 4)
        ev_mean = eval_loss_mean(eval_rows)
        ep_s = round(time.time() - t_ep, 1)
        history.append({"epoch": ep, "train_loss": tr_mean, "eval_loss": ev_mean, "seconds": ep_s})
        print(f"[E36] Epoch {ep}/{args.epochs} DONE in {ep_s}s: train_loss={tr_mean:.4f} | heldout_eval_loss={ev_mean:.4f}", flush=True)

        if ev_mean < best_val or not (best_dir / "adapter_model.safetensors").is_file():
            if ev_mean < best_val:
                best_val = ev_mean
            if best_dir.exists():
                shutil.rmtree(best_dir)
            peft_model.save_pretrained(str(best_dir))
            pack_best_zip()
            print(f"  [SAVED & ZIPPED BEST] eval_loss={best_val:.4f} -> {ZIP_OUT} ({ZIP_OUT.stat().st_size/1e6:.2f} MB)", flush=True)

    pack_best_zip()
    print(f"=== E36 COLAB TRAINING COMPLETE in {round(time.time()-t_all,1)}s: base_loss={base_val_loss} -> best_loss={best_val} -> {ZIP_OUT} ({ZIP_OUT.stat().st_size/1e6:.2f} MB) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
