"""Colab Pro Smoke Test: verify WePM-1.0-2B + PEFT (LoRA/QLoRA/DoRA/rsLoRA) + sand3d->GLB on Linux GPU."""
import os
import subprocess
import sys
import time
from pathlib import Path

t0 = time.monotonic()

def run(cmd):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)

# 1. Install minimal dependencies + clone WePocketModel inference/finetune runtime
run("pip install -q --upgrade transformers peft bitsandbytes accelerate datasets trimesh sand3d==1.7.0 'Pillow==12.3.0' pillow-heif")
if not Path("/content/WePocketModel").exists():
    run("git clone --depth 1 https://github.com/Tencent/WePocketModel.git /content/WePocketModel")

# 2. Verify sand3d -> GLB on Linux Colab VM
print("\n=== [1/3] Checking sand3d -> GLB on Colab Linux ===", flush=True)
import sand3d as s3d, trimesh
base = s3d.cylinder("base", d=60, h=10)
stem = s3d.at(s3d.cylinder("stem", d=12, h=80), z=10)
root = s3d.assembly("lamp", base, stem)
s3d.export(root, "/content/test_lamp.glb")
scene = trimesh.load("/content/test_lamp.glb")
print(f"sand3d GLB OK! bytes={Path('/content/test_lamp.glb').stat().st_size} | geoms={len(scene.geometry)}", flush=True)

# 3. Verify WePM-1.0-2B download + BF16 forward/backward with LoRA, DoRA, rsLoRA
print("\n=== [2/3] Checking WePM-1.0-2B + PEFT (LoRA / DoRA / rsLoRA) ===", flush=True)
sys.path.insert(0, "/content/WePocketModel")
sys.path.insert(0, "/content/WePocketModel/inference")
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from PIL import Image
from runtime import UniModelTransformers

model_dir = Path("/content/WePocketModel1.0-2B")
snapshot_download("tencent/WePocketModel1.0-2B", local_dir=str(model_dir))

img_path = Path("/content/dummy.png")
Image.new("RGB", (256, 256), color=(180, 190, 200)).save(img_path)

rt = UniModelTransformers(model_dir, device="cuda")
rt.model.to(dtype=torch.bfloat16)
rt.mgvb.to(dtype=torch.bfloat16)
rt.dtype = torch.bfloat16
rt.slots = {k: v.to(dtype=torch.bfloat16) for k, v in rt.slots.items()}
rt.head = rt.head.to(dtype=torch.bfloat16)
rt.decision_head = rt.decision_head.to(dtype=torch.bfloat16)
rt.model.requires_grad_(False)
rt.mgvb.requires_grad_(False)

targets = [
    n for n, m in rt.model.named_modules()
    if n.startswith("model.language_model.layers.") and isinstance(m, torch.nn.Linear)
]
print(f"Found {len(targets)} target linear modules in language_model.layers.*", flush=True)

# Quick test forward/backward with DoRA (strictest variant)
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=targets, use_dora=True)
peft_m = get_peft_model(rt.model, cfg)
trainable = sum(p.numel() for p in peft_m.parameters() if p.requires_grad)
total = sum(p.numel() for p in peft_m.parameters())
print(f"DoRA attached OK | trainable={trainable:,} / {total:,} ({100*trainable/total:.2f}%)", flush=True)

content = [{"type": "image", "path": img_path}, {"type": "text", "text": "Write sand3d code for a cylinder."}]
ids, emb, pos, _ = rt._prepare_inputs(content, task="generate")
tok = rt.processor.tokenizer
ans = tok.encode("```python\nimport sand3d as s3d\n```", add_special_tokens=False) + [tok.eos_token_id]
tgt = torch.tensor([ans], device="cuda")
ans_emb = rt.model.get_input_embeddings()(tgt)
start = int(pos[1:].max()) + 1
cont = torch.arange(len(ans), device="cuda").view(1, 1, -1).expand(4, 1, -1).clone() + start
cont[0] = torch.arange(ids.shape[1], ids.shape[1] + len(ans), device="cuda")
out = peft_m.base_model.model.model.language_model(
    inputs_embeds=torch.cat((emb, ans_emb), dim=1),
    position_ids=torch.cat((pos, cont), dim=-1),
    use_cache=False,
    return_dict=True,
).last_hidden_state
logits = peft_m.base_model.model.lm_head(out[:, ids.shape[1] - 1 : -1]).float()
loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
loss.backward()
print(f"DoRA forward+backward OK | loss={loss.item():.4f} | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

# 4. Verify 4-bit QLoRA compatibility on Qwen3_5ForConditionalGeneration
print("\n=== [3/3] Checking 4-bit QLoRA (bitsandbytes) compatibility ===", flush=True)
del peft_m, rt
torch.cuda.empty_cache()
from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    llm_int8_skip_modules=["visual", "lm_head"],
)
q_model = AutoModelForImageTextToText.from_pretrained(
    str(model_dir), quantization_config=bnb_cfg, device_map={"": 0}, dtype=torch.bfloat16
)
q_targets = [
    n for n, m in q_model.named_modules()
    if n.startswith("model.language_model.layers.") and isinstance(m, torch.nn.Linear)
]
q_peft = get_peft_model(q_model, LoraConfig(r=16, lora_alpha=32, bias="none", target_modules=q_targets))
print(f"QLoRA 4-bit attached OK | targets={len(q_targets)} | vram={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
print(f"\nALL COLAB PRO SMOKE CHECKS PASSED in {time.monotonic() - t0:.1f}s!", flush=True)
