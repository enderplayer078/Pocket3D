"""E11 Phase 2: Colab Pro L4 Training Pipeline for WePocketModel1.0-4B
(Stage A: rsLoRA r=32 SFT -> Stage B: 100-Step G=4 Verifiable SigLIP + CIELAB GRPO-RLVR).

Strictly follows CP412704 Lab Rule #1 (SFT Baseline vs GRPO-RLVR on exact same held-out E11-Bench-50)
and Pocket3D Direct-to-Drive atomic checkpoint discipline.

Estimated budget on Colab Pro NVIDIA L4 (22 GB VRAM, 2.73 Units/hr):
  - Stage A SFT (1,850 x 2 ep, ~20-35 min)
  - Stage B GRPO (100 steps x G=4, ~5ms reward, ~45-70 min)
  - Total: ~1.2 - 1.8 hours (~3.5 - 5.5 Compute Units; budget cap 8.2 Units)

Usage (in Colab Pro after mounting Drive):
  python -u train_e11_wepm4b_sft_grpo.py --bundle /content/e11_wepm4b_bundle.zip [--smoke-test]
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
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

WORK_DIR = Path("/content/e11_work")
BUNDLE_DIR = WORK_DIR / "bundle"
OUT_DIR = WORK_DIR / "out"
REPO_DIR = Path("/content/WePocketModel")
MODEL_DIR = Path("/content/WePocketModel1.0-4B")
DRIVE_SYNC_DIR = Path("/content/drive/MyDrive/Pocket3D_E11")
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def _drive_available() -> bool:
    return Path("/content/drive/MyDrive").is_dir()


def sync_file_to_drive(local_file: Path, dst_name: str | None = None) -> None:
    if not _drive_available() or not local_file.is_file():
        return
    DRIVE_SYNC_DIR.mkdir(parents=True, exist_ok=True)
    dst = DRIVE_SYNC_DIR / (dst_name or local_file.name)
    tmp = DRIVE_SYNC_DIR / f".tmp_{dst.name}"
    shutil.copy2(local_file, tmp)
    tmp.replace(dst)
    print(f"  [DRIVE SYNC OK] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)


def pack_bf16_adapter(src_dir: Path, zip_stem: str) -> Path | None:
    if not (src_dir / "adapter_model.safetensors").is_file():
        return None
    import torch
    from safetensors.torch import load_file, save_file

    stage_root = WORK_DIR / "bf16_stage"
    tmp_dir = stage_root / zip_stem
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.name == "adapter_model.safetensors":
            sd = load_file(str(f))
            save_file({k: v.to(torch.bfloat16) for k, v in sd.items()}, str(tmp_dir / f.name))
        elif f.is_file():
            shutil.copy2(f, tmp_dir / f.name)
    zp = OUT_DIR / f"{zip_stem}.zip"
    zp.unlink(missing_ok=True)
    subprocess.run(["zip", "-rq", str(zp), zip_stem], cwd=str(stage_root), check=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    sync_file_to_drive(zp)
    return zp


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
    if not (MODEL_DIR / "config.json").is_file():
        from huggingface_hub import snapshot_download

        print("[Model] Downloading tencent/WePocketModel1.0-4B...", flush=True)
        snapshot_download("tencent/WePocketModel1.0-4B", local_dir=str(MODEL_DIR))


def unpack_bundle(bundle_zip: Path) -> Path:
    if (BUNDLE_DIR / "data" / "sft_train.jsonl").is_file():
        return BUNDLE_DIR
    if not bundle_zip.is_file():
        raise FileNotFoundError(f"Bundle zip not found: {bundle_zip}")
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    _sh(f'unzip -q -o "{bundle_zip}" -d "{BUNDLE_DIR}"')
    return BUNDLE_DIR


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_rslora_config(r: int = 32):
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=r * 2,
        lora_dropout=0.05,
        bias="none",
        use_rslora=True,
        target_modules=r"model\.language_model\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)",
    )


def prepare_text_prompt(rt, prompt_text: str):
    import torch

    content = [{"type": "text", "text": prompt_text}]
    with torch.no_grad():
        ids, emb, pos, _ = rt._prepare_inputs(content, task="generate")
    return ids, emb.to(dtype=torch.bfloat16), pos


def sft_loss(rt, prompt_text: str, completion_text: str, max_length: int = 1280):
    import torch
    import torch.nn.functional as F

    ids, emb, pos = prepare_text_prompt(rt, prompt_text)
    tok = rt.processor.tokenizer
    ans = tok.encode(completion_text, add_special_tokens=False)
    eos = rt.config.get("eos_token_id") or tok.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]
    if not ans or ans[-1] != eos:
        ans.append(eos)
    if len(ans) > 420 or len(ans) + ids.shape[1] > max_length:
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


def sequence_token_logprobs(rt, ids, emb, pos, token_ids: list[int], requires_grad: bool):
    import torch
    import torch.nn.functional as F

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
    logits = rt.model.lm_head(hidden[:, ids.shape[1] - 1 : -1]).float()
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).squeeze(0)


def _sample_id_1d(logits_1d, temperature: float, top_p: float) -> int:
    import torch
    import torch.nn.functional as F

    clean = torch.nan_to_num(logits_1d.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    if temperature <= 1e-4:
        return int(clean.argmax().item())
    scaled = clean / temperature
    top_v, top_i = torch.topk(scaled, k=64)
    probs = F.softmax(top_v, dim=-1).clamp(min=0.0)
    cdf = torch.cumsum(probs, dim=-1)
    cutoff = cdf > top_p
    cutoff[1:] = cutoff[:-1].clone()
    cutoff[0] = False
    probs[cutoff] = 0.0
    total_p = probs.sum()
    if not torch.isfinite(total_p) or total_p <= 0:
        return int(top_i[0].item())
    probs = probs / total_p
    return int(top_i[torch.multinomial(probs, 1)].item())


def sample_batch(rt, ids, emb, pos, *, group_size: int, max_new_tokens: int, temperature: float, top_p: float = 0.95):
    import torch

    tok = rt.processor.tokenizer
    stop_ids = rt._stop_token_ids()
    eos_pad = next(iter(stop_ids))
    with torch.no_grad():
        emb_b = emb.expand(group_size, -1, -1).contiguous()
        pos_b = pos.expand(4, group_size, -1).contiguous()
        out = rt.model.model.language_model(inputs_embeds=emb_b, position_ids=pos_b, use_cache=True, return_dict=True)
        past_kv = out.past_key_values
        cur_pos_0 = ids.shape[1]
        cur_mrope = int(pos[1:].max()) + 1

        logits_b = rt.model.lm_head(out.last_hidden_state[:, -1])
        next_ids = [_sample_id_1d(logits_b[bi], temperature, top_p) for bi in range(group_size)]
        gens: list[list[int]] = [[] for _ in range(group_size)]
        done = [False] * group_size

        for _ in range(max_new_tokens):
            for bi in range(group_size):
                if done[bi]:
                    continue
                nid = next_ids[bi]
                gens[bi].append(nid)
                if nid in stop_ids:
                    done[bi] = True
            if all(done):
                break
            feed = [eos_pad if done[bi] else next_ids[bi] for bi in range(group_size)]
            tok_t = torch.tensor(feed, device="cuda", dtype=torch.long).unsqueeze(1)
            tok_emb = rt.model.get_input_embeddings()(tok_t).to(dtype=torch.bfloat16)
            step_pos = torch.full((4, group_size, 1), cur_mrope, device="cuda", dtype=torch.long)
            step_pos[0] = cur_pos_0
            out = rt.model.model.language_model(
                inputs_embeds=tok_emb, position_ids=step_pos, past_key_values=past_kv, use_cache=True, return_dict=True
            )
            past_kv = out.past_key_values
            logits_b = rt.model.lm_head(out.last_hidden_state[:, -1])
            next_ids = [
                eos_pad if done[bi] else _sample_id_1d(logits_b[bi], temperature, top_p)
                for bi in range(group_size)
            ]
            cur_pos_0 += 1
            cur_mrope += 1
        del past_kv, out, emb_b, pos_b

    results = []
    for bi in range(group_size):
        tids = gens[bi] if gens[bi] else [eos_pad]
        results.append((tids, tok.decode(tids, skip_special_tokens=True).strip()))
    return results


def eval_on_bench_50(rt, bench: dict[str, Any], siglip_scorer, tag: str) -> dict[str, Any]:
    from src.e11_architect.verifier import score_task_a, score_task_b

    rt.model.gradient_checkpointing_disable()
    rt.model.eval()
    scores_a = []
    for item in bench["thai3d_hard_25"]:
        ids, emb, pos = prepare_text_prompt(rt, item["prompt_full"])
        (_, raw) = sample_batch(rt, ids, emb, pos, group_size=1, max_new_tokens=180, temperature=0.0)[0]
        sc = score_task_a(raw, item, siglip_sim_fn=siglip_scorer.similarity)
        scores_a.append({"id": item["id"], "raw": raw, "score": sc})

    scores_b = []
    for item in bench["recolor_25"]:
        ids, emb, pos = prepare_text_prompt(rt, item["prompt_full"])
        (_, raw) = sample_batch(rt, ids, emb, pos, group_size=1, max_new_tokens=320, temperature=0.0)[0]
        sc = score_task_b(raw, item)
        scores_b.append({"id": item["id"], "raw": raw, "score": sc})

    def _m(xs: list[float]) -> float:
        return round(sum(xs) / max(len(xs), 1), 4)

    summary = {
        "tag": tag,
        "task_a_r_arch": _m([x["score"]["reward"] for x in scores_a]),
        "task_a_route_pose_acc": _m([1.0 if x["score"]["route_pose_exact"] else 0.0 for x in scores_a]),
        "task_a_homonym_noun_acc": _m([1.0 if x["score"]["homonym_noun_ok"] else 0.0 for x in scores_a]),
        "task_a_trap_hits": sum(1 for x in scores_a if x["score"]["trap_hit"]),
        "task_b_r_recolor": _m([x["score"]["reward"] for x in scores_b]),
        "task_b_cluster_f1": _m([x["score"]["r_cluster_f1"] for x in scores_b]),
        "task_b_untouched_leakage": _m([x["score"]["untouched_leakage_rate"] for x in scores_b]),
        "task_b_shading_mono": _m([x["score"]["r_shading_mono"] for x in scores_b]),
    }
    print(f"  [EVAL {tag}] {json.dumps(summary)}", flush=True)
    return {"summary": summary, "details_a": scores_a, "details_b": scores_b}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DRIVE_SYNC_DIR / "e11_wepm4b_bundle.zip")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grpo-steps", type=int, default=100)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_all = time.monotonic()
    bootstrap()
    bdir = unpack_bundle(args.bundle)
    sys.path.insert(0, str(bdir))
    sys.path.insert(0, str(REPO_DIR))
    sys.path.insert(0, str(REPO_DIR / "inference"))

    import numpy as np
    import torch
    import transformers
    from peft import PeftModel, get_peft_model
    from runtime import UniModelTransformers

    from src.e11_architect.siglip_scorer import SigLIPTextScorer
    from src.e11_architect.verifier import score_task_a, score_task_b

    transformers.utils.logging.set_verbosity_error()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Colab Pro L4 or A100 BF16 GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    print(f"[GPU] {gpu_name} ({vram_gb} GB VRAM, BF16 OK)", flush=True)

    sft_train = load_jsonl(bdir / "data" / "sft_train.jsonl")
    sft_val = load_jsonl(bdir / "data" / "sft_val.jsonl")
    grpo_rows = load_jsonl(bdir / "data" / "grpo_prompts.jsonl")
    bench = json.loads((bdir / "data" / "e11_bench_50.json").read_text(encoding="utf-8"))

    if args.smoke_test:
        sft_train, sft_val = sft_train[:16], sft_val[:6]
        args.epochs, args.grpo_steps, args.group_size = 1, 2, 2

    siglip = SigLIPTextScorer(device="cuda")
    rt = UniModelTransformers(MODEL_DIR, device="cuda")
    rt.model.to(dtype=torch.bfloat16)
    rt.mgvb.to(dtype=torch.bfloat16).requires_grad_(False).eval()
    rt.dtype = torch.bfloat16
    rt.slots = {k: v.to(device="cuda", dtype=torch.bfloat16) for k, v in rt.slots.items()}
    rt.head = rt.head.to(device="cuda", dtype=torch.bfloat16)
    rt.decision_head = rt.decision_head.to(device="cuda", dtype=torch.bfloat16)
    rt.model.requires_grad_(False)
    rt.model.model.visual.eval()

    # =========================================================================
    # STAGE A: rsLoRA (r=32) SFT on 1,850 Task A + Task B Verified Pairs
    # =========================================================================
    sft_adp = OUT_DIR / "adapters" / "e11_wepm4b_sft"
    print(f"\n=== STAGE A: WePM-4B rsLoRA SFT ({len(sft_train)} x {args.epochs} ep) ===", flush=True)
    torch.manual_seed(42)
    peft_model = get_peft_model(rt.model, build_rslora_config(r=32))
    rt.model = peft_model.get_base_model()
    rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    params = [p for p in peft_model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    print(f"Trainable rsLoRA params: {trainable:,}", flush=True)

    grad_accum = 4 if args.smoke_test else 8
    total_steps = max(1, (len(sft_train) * args.epochs) // grad_accum)
    warmup = max(2, int(total_steps * 0.05))
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup)
        if s < warmup
        else 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    t_sft = time.monotonic()
    rt.model.train()
    opt.zero_grad(set_to_none=True)
    opt_step, micro, run_loss = 0, 0, 0.0
    sft_curve = []
    for ep in range(args.epochs):
        order = list(range(len(sft_train)))
        random.Random(42 + ep).shuffle(order)
        for idx in order:
            row = sft_train[idx]
            loss = sft_loss(rt, row["prompt"], row["completion"])
            if loss is None or not torch.isfinite(loss):
                continue
            (loss / grad_accum).backward()
            run_loss += float(loss.item())
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                avg_l = round(run_loss / grad_accum, 4)
                run_loss = 0.0
                if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_steps:
                    sft_curve.append({"step": opt_step, "loss": avg_l})
                    print(
                        f"  [SFT] step {opt_step:03d}/{total_steps} | loss={avg_l:.4f} | "
                        f"vram={torch.cuda.max_memory_allocated() / (2**30):.2f} GiB | {time.monotonic() - t_sft:.0f}s",
                        flush=True,
                    )
            if args.smoke_test and opt_step >= 2:
                break
        if args.smoke_test and opt_step >= 2:
            break

    # Compute held-out val loss
    rt.model.eval()
    val_losses = []
    with torch.no_grad():
        for vrow in sft_val:
            vl = sft_loss(rt, vrow["prompt"], vrow["completion"])
            if vl is not None and torch.isfinite(vl):
                val_losses.append(float(vl.item()))
    val_loss = round(sum(val_losses) / max(len(val_losses), 1), 4)
    sft_sec = round(time.monotonic() - t_sft, 1)
    sft_adp.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(sft_adp))
    pack_bf16_adapter(sft_adp, "e11_wepm4b_sft_bf16")
    sft_eval = None if args.smoke_test else eval_on_bench_50(rt, bench, siglip, "e11_sft")
    print(f"[STAGE A DONE] val_loss={val_loss} | {sft_sec/60:.1f} min", flush=True)

    rt.model = peft_model.unload()
    del peft_model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE B: On-Policy Verifiable GRPO-RLVR (SigLIP + CIELAB, ~5ms reward!)
    # =========================================================================
    print(f"\n=== STAGE B: WePM-4B Verifiable GRPO ({args.grpo_steps} steps x G={args.group_size}) ===", flush=True)
    torch.manual_seed(1234)
    peft_model = PeftModel.from_pretrained(rt.model, str(sft_adp), adapter_name="policy", is_trainable=True)
    peft_model.load_adapter(str(sft_adp), adapter_name="ref", is_trainable=False)
    peft_model.set_adapter("policy")
    rt.model = peft_model.get_base_model()

    pol_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and "policy" in n]
    opt = torch.optim.AdamW(pol_params, lr=2.5e-5, weight_decay=0.0)

    grpo_adp_best = OUT_DIR / "adapters" / "e11_wepm4b_grpo_best"
    grpo_adp_final = OUT_DIR / "adapters" / "e11_wepm4b_grpo_final"
    t_grpo = time.monotonic()
    rl_curve = []
    recent_r: list[float] = []
    best_ma = -1.0
    active_updates = 0

    for step in range(1, args.grpo_steps + 1):
        row = grpo_rows[(step - 1) % len(grpo_rows)]
        task = row["task"]
        max_toks = 190 if task == "task_a" else 320
        ids, emb, pos = prepare_text_prompt(rt, row["prompt"])

        peft_model.set_adapter("policy")
        rt.model.gradient_checkpointing_disable()
        rt.model.eval()
        completions = sample_batch(
            rt, ids, emb, pos, group_size=args.group_size, max_new_tokens=max_toks, temperature=0.80, top_p=0.95
        )

        # Verifiable ~5ms reward
        if task == "task_a":
            ver_res = [score_task_a(txt, row["gt"], siglip_sim_fn=siglip.similarity) for _, txt in completions]
        else:
            ver_res = [score_task_b(txt, row["gt"]) for _, txt in completions]

        rewards = np.array([v["reward"] for v in ver_res], dtype=np.float32)
        mean_r, std_r = float(rewards.mean()), float(rewards.std())
        recent_r.append(mean_r)
        ma10 = float(np.mean(recent_r[-10:]))

        updated = False
        mean_kl = 0.0
        if std_r > 1e-4 or args.smoke_test:
            adv = (rewards - mean_r) / (std_r + 1e-6) if std_r > 1e-4 else np.array([0.5, -0.5])[: args.group_size]
            peft_model.set_adapter("ref")
            rt.model.eval()
            with torch.no_grad():
                ref_lps = [sequence_token_logprobs(rt, ids, emb, pos, tids, requires_grad=False).detach() for tids, _ in completions]

            peft_model.set_adapter("policy")
            rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            rt.model.train()
            opt.zero_grad(set_to_none=True)
            kl_acc, valid_g = 0.0, 0
            for gi, (tids, _) in enumerate(completions):
                pol_lp = sequence_token_logprobs(rt, ids, emb, pos, tids, requires_grad=True)
                log_ratio = (ref_lps[gi] - pol_lp).clamp(-10.0, 10.0)
                k3_kl = torch.exp(log_ratio) - log_ratio - 1.0
                loss_g = (-(float(adv[gi]) * pol_lp).mean() + args.beta_kl * k3_kl.mean()) / args.group_size
                if torch.isfinite(loss_g):
                    loss_g.backward()
                    kl_acc += float(k3_kl.mean().item())
                    valid_g += 1
                del pol_lp, log_ratio, k3_kl, loss_g
            if valid_g > 0:
                torch.nn.utils.clip_grad_norm_(pol_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                mean_kl = round(kl_acc / valid_g, 5)
                updated = True
                active_updates += 1
            del ref_lps
            torch.cuda.empty_cache()

        rl_curve.append({
            "step": step, "task": task, "mean_r": round(mean_r, 4),
            "ma10_r": round(ma10, 4), "std_r": round(std_r, 4), "kl": mean_kl, "updated": updated,
        })
        if step == 1 or step % 10 == 0 or step == args.grpo_steps:
            print(
                f"  [GRPO] step {step:03d}/{args.grpo_steps} ({task}) | R={mean_r:.3f} ma10={ma10:.3f} "
                f"kl={mean_kl:.4f} upd={int(updated)} | {(time.monotonic() - t_grpo)/60:.1f}m",
                flush=True,
            )

        if not args.smoke_test and step >= 15 and ma10 > best_ma:
            best_ma = ma10
            grpo_adp_best.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(grpo_adp_best), selected_adapters=["policy"])

        if not args.smoke_test and step % 25 == 0 and step < args.grpo_steps:
            ck = OUT_DIR / "adapters" / "e11_wepm4b_grpo_latest"
            ck.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(ck), selected_adapters=["policy"])
            pack_bf16_adapter(ck / "policy", "e11_wepm4b_grpo_latest_bf16")

    grpo_adp_final.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(grpo_adp_final), selected_adapters=["policy"])
    pack_bf16_adapter(grpo_adp_final / "policy", "e11_wepm4b_grpo_final_bf16")
    if (grpo_adp_best / "policy" / "adapter_model.safetensors").is_file():
        pack_bf16_adapter(grpo_adp_best / "policy", "e11_wepm4b_grpo_best_bf16")

    grpo_eval = None if args.smoke_test else eval_on_bench_50(rt, bench, siglip, "e11_grpo_final")
    grpo_sec = round(time.monotonic() - t_grpo, 1)

    report = {
        "experiment": "E11_WePM4B_Thai3D_Architect_RLVR",
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "smoke_test": args.smoke_test,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (2**30), 2),
        "total_minutes": round((time.monotonic() - t_all) / 60.0, 2),
        "stage_a_sft": {
            "train_rows": len(sft_train),
            "val_loss": val_loss,
            "seconds": sft_sec,
            "loss_curve": sft_curve,
            "eval_bench_50": sft_eval["summary"] if sft_eval else None,
        },
        "stage_b_grpo": {
            "steps": args.grpo_steps,
            "group_size": args.group_size,
            "active_updates": active_updates,
            "best_ma10": round(best_ma, 4),
            "seconds": grpo_sec,
            "rl_curve": rl_curve,
            "eval_bench_50": grpo_eval["summary"] if grpo_eval else None,
        },
    }
    rep_path = OUT_DIR / "e11_colab_train_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    sync_file_to_drive(rep_path)
    print("\n=== E11 COLAB TRAINING COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "stage_b_grpo"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
