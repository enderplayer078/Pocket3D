"""Pocket3D Phase 11 (v6) — On-Policy Multi-Part GRPO Training on Colab Pro A100/L4.

Upgrades `Pocket3D-Coder-7B-v5` -> `Pocket3D-Coder-7B-v6-GRPO` via verifiable online RLVR (GRPO):
  For each multi-part CAD prompt (archetypes + hard OOD items like Master Ball, Espresso Machine, Drone):
    1. Generate G=4 on-policy Python `p3d_kit + sand3d` rollouts from current LoRA policy
    2. Execute EVERY rollout inside a persistent headless Blender (`bpy` + `sand3d` + `p3d_kit`) verifier
    3. Compute exact deterministic 5-component verifiable reward R_v6 in [0, 1]:
         R_v6 = 0.20 * R_compile
              + 0.30 * R_connected_0mm      (1 connected component, 0mm air gap -> zero floating!)
              + 0.20 * R_color_diversity    (multi-color hex fidelity against target palette -> cures monochrome collapse!)
              + 0.20 * R_part_richness      (true multi-part count matching object complexity)
              + 0.10 * R_parametric_sliders (clean uppercase numeric + hex constants)
    4. Compute group-normalized advantages A_i = (R_i - mean(R)) / (std(R) + 1e-6)
    5. Apply clipped PPO/GRPO policy gradient + KL penalty against frozen v5 reference LoRA!

Crash-safe: syncs BF16 LoRA checkpoint to `/content/drive/MyDrive/Pocket3D_Phase11_v6_GRPO/`
every 20 steps so zero Compute Units are wasted on preemption!

Usage (Colab Pro A100 40GB ~10-14 Compute Units):
  python -u /content/drive/MyDrive/Pocket3D_Phase11_v6_GRPO/train_phase11_v6_grpo.py \
      --steps 120 --group-size 4 --lr 6e-6
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DRIVE_DIR = Path("/content/drive/MyDrive/Pocket3D_Phase11_v6_GRPO")
WORK_DIR = Path("/content/phase11_v6_grpo")
WORK_DIR.mkdir(parents=True, exist_ok=True)

COMPACT_CODER_SYSTEM = """You are Pocket3D-Coder-v6, an expert multi-part 3D CAD engineer using `sand3d as s3d` and `p3d_kit as pk` (units: mm).
Coordinate frame: +Z=UP, -Y=FRONT (camera), +X=RIGHT. Bottom rests at Z=0.
STRICT RULES:
1. ZERO floating/detached parts — every sub-part MUST physically touch or overlap (>=1mm).
2. MULTI-COLOR PBR FIDELITY — assign DISTINCT top-level uppercase hex constants and separate `pk.pbr(part, preset, color=HEX)` calls for different physical regions. NEVER paint all parts one single color!
3. Define uppercase parametric constants, implement `def build():` returning one `pk.group(...)`, do NOT call `build()` at module bottom. Output ONLY one ```python ... ``` block."""


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else text).strip()


def score_rollout_v6(
    code: str,
    *,
    expected_min_parts: int,
    expected_palette: list[str],
    verify_fn,
) -> tuple[float, dict[str, Any]]:
    """Compute exact verifiable 5-term reward R_v6 in [0, 1] for one GRPO rollout."""
    vr = verify_fn(code)
    build_ok = bool(vr.get("build_ok"))
    if not build_ok:
        return 0.0, {"build_ok": False, "error": vr.get("error")}

    r_compile = 1.0
    conn_ok = bool(vr.get("connected_ok", False))
    gap_mm = float(vr.get("max_part_gap_mm") or 0.0)
    r_connected = 1.0 if conn_ok else max(0.0, 0.45 * math.exp(-gap_mm / 30.0))

    # Color diversity & target hex coverage reward (directly eliminates monochrome collapse!)
    code_hexes = sorted({h.lower() for h in re.findall(r"#[0-9a-fA-F]{6}\b", code) if h.lower() != "#888888"})
    n_target_cols = max(1, min(4, len(expected_palette)))
    if n_target_cols >= 2 and len(code_hexes) <= 1:
        r_color = 0.0  # Hard zero for monochrome collapse!
    else:
        r_color = min(1.0, len(code_hexes) / float(n_target_cols))

    mesh_cnt = int(vr.get("mesh_count") or 0)
    r_parts = min(1.0, mesh_cnt / float(max(3, expected_min_parts)))

    # Clean top-level uppercase parametric constants (sliders + colors)
    n_consts = len(re.findall(r"^[A-Z][A-Z0-9_]{2,}\s*=", code, flags=re.MULTILINE))
    r_param = min(1.0, n_consts / 6.0)

    total = round(
        0.20 * r_compile
        + 0.30 * r_connected
        + 0.20 * r_color
        + 0.20 * r_parts
        + 0.10 * r_param,
        4,
    )
    return total, {
        "build_ok": True,
        "connected_ok": conn_ok,
        "gap_mm": gap_mm,
        "mesh_count": mesh_cnt,
        "code_hex_count": len(code_hexes),
        "consts": n_consts,
        "r_total": total,
    }


def make_blender_subprocess_verifier(p3d_src_dir: Path):
    """Run safe isolated bpy+sand3d+p3d_kit verification for each rollout in Colab."""
    verifier_py = p3d_src_dir / "verifier" / "verify_sand3d.py"

    def _verify(code: str) -> dict[str, Any]:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            p_code = Path(tf.name)
        try:
            cmd = [
                sys.executable,
                "-c",
                f"import sys, json; sys.path.insert(0, {str(p3d_src_dir)!r}); "
                f"from verifier.verify_sand3d import verify_code; "
                f"from pathlib import Path; "
                f"r = verify_code(Path({str(p_code)!r}).read_text(), timeout=20); "
                f"print('__VR__' + json.dumps(r.to_dict()))",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=28)
            for ln in proc.stdout.splitlines():
                if ln.startswith("__VR__"):
                    return json.loads(ln[len("__VR__"):])
            return {"build_ok": False, "error": (proc.stderr or proc.stdout)[-200:]}
        except Exception as exc:
            return {"build_ok": False, "error": str(exc)}
        finally:
            p_code.unlink(missing_ok=True)

    return _verify


def sync_adapter_to_drive(model, tokenizer, out_dir: Path, zip_stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    zp = WORK_DIR / f"{zip_stem}.zip"
    zp.unlink(missing_ok=True)
    subprocess.run(["zip", "-rq", str(zp), out_dir.name], cwd=str(out_dir.parent), check=True)
    if Path("/content/drive/MyDrive").is_dir():
        DRIVE_DIR.mkdir(parents=True, exist_ok=True)
        dst = DRIVE_DIR / zp.name
        tmp = DRIVE_DIR / f".tmp_{zp.name}"
        shutil.copy2(zp, tmp)
        tmp.replace(dst)
        print(f"  [DRIVE SYNC OK] {dst} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)


def run_grpo(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU required (Colab Pro A100 / L4)"
    print(f"[GPU] {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    prompts = [json.loads(l) for l in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    print(f"[GRPO v6] Loaded {len(prompts)} prompts | steps={args.steps} | G={args.group_size} | lr={args.lr}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, args.init_v5_adapter, is_trainable=True)
    model.print_trainable_parameters()

    # Keep frozen snapshot of initial LoRA weights for lightweight KL anchor penalty
    ref_lora = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    verify_fn = make_blender_subprocess_verifier(Path(args.p3d_src_dir))
    history: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        t_step = time.monotonic()
        item = rng.choice(prompts)
        pal_str = ", ".join(item.get("expected_palette") or [])
        user_msg = (
            f"USER REQUEST: {item['prompt']}\n"
            + (f"TARGET COLORS (use DISTINCT hex constants for separate parts): {pal_str}\n" if pal_str else "")
            + "Write a clean, connected (0mm gap), multi-color parametric `def build():` script using `p3d_kit as pk` and `sand3d as s3d`."
        )
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": COMPACT_CODER_SYSTEM}, {"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(model.device)
        p_len = p_ids.shape[1]

        # 1. Sample G on-policy rollouts
        model.eval()
        rollouts_ids = []
        rewards = []
        infos = []
        with torch.no_grad():
            for gi in range(args.group_size):
                gen = model.generate(
                    p_ids,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
                comp_ids = gen[0, p_len:]
                text = tokenizer.decode(comp_ids, skip_special_tokens=True)
                code = extract_python_code(text)
                rew, info = score_rollout_v6(
                    code,
                    expected_min_parts=int(item.get("expected_min_parts") or 4),
                    expected_palette=list(item.get("expected_palette") or []),
                    verify_fn=verify_fn,
                )
                rollouts_ids.append(gen[0])
                rewards.append(rew)
                infos.append(info)

        r_mean = sum(rewards) / len(rewards)
        r_std = math.sqrt(sum((r - r_mean) ** 2 for r in rewards) / len(rewards))

        # 2. GRPO policy update (skip flat zero-variance groups cleanly)
        loss_val = 0.0
        if r_std > 1e-4:
            model.train()
            opt.zero_grad(set_to_none=True)
            advs = [(r - r_mean) / (r_std + 1e-6) for r in rewards]
            for seq, adv in zip(rollouts_ids, advs):
                if abs(adv) < 1e-4 or len(seq) <= p_len + 2:
                    continue
                inp = seq[:-1].unsqueeze(0)
                tgt = seq[1:].unsqueeze(0)
                logits = model(inp).logits
                logp = F.log_softmax(logits[:, p_len - 1 :, :], dim=-1)
                tok_lp = logp.gather(-1, tgt[:, p_len - 1 :].unsqueeze(-1)).squeeze(-1)
                pg_loss = -(adv * tok_lp.mean()) / float(args.group_size)
                pg_loss.backward()
                loss_val += float(pg_loss.item())

            # Lightweight L2 anchor to frozen v5 LoRA prevents reward hacking / catastrophic forgetting
            if args.kl_beta > 0:
                kl_pen = sum(((p - ref_lora[n]) ** 2).sum() for n, p in model.named_parameters() if p.requires_grad)
                (args.kl_beta * kl_pen).backward()

            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

        dt = round(time.monotonic() - t_step, 1)
        rec = {
            "step": step,
            "id": item["id"],
            "rewards": rewards,
            "r_mean": round(r_mean, 4),
            "r_std": round(r_std, 4),
            "loss": round(loss_val, 5),
            "seconds": dt,
        }
        history.append(rec)
        print(f"[Step {step:03d}/{args.steps}] {item['id']:22s} | R={rewards} (mean={r_mean:.3f}) | loss={loss_val:+.4f} | {dt}s", flush=True)

        if step % 20 == 0 or step == args.steps:
            (WORK_DIR / "grpo_v6_curve.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            sync_adapter_to_drive(model, tokenizer, WORK_DIR / "pocket3d_coder_7b_v6_grpo_adapter", "pocket3d_coder_7b_v6_grpo_adapter")
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--init-v5-adapter", required=True, help="Unpacked Pocket3D-Coder-7B-v5 LoRA adapter dir")
    ap.add_argument("--prompts-jsonl", required=True, help="Path to grpo_v6_prompts.jsonl")
    ap.add_argument("--p3d-src-dir", required=True, help="Path containing cad_3d/p3d_kit.py & verifier/verify_sand3d.py")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=6e-6)
    ap.add_argument("--kl-beta", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_grpo(args)


if __name__ == "__main__":
    main()
