#!/usr/bin/env python3
"""
Step 4: Evaluate held-out benchmark (Baseline vs SFT vs DPO), Fuse LoRA,
Quantize to MLX 8-bit/4-bit, and optionally upload to Hugging Face Hub.

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/4_eval_and_export.py --scale v0.1 --bits 8
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/4_eval_and_export.py --scale v0.1 --bits 8 --hf-repo <user>/idiolect-asr-0.6b-koen-mlx
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import HfApi, snapshot_download
from mlx.utils import tree_flatten
from mlx_audio.stt import load as load_stt
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import DEFAULT_MODEL_ID, error_rate, has_filler

DATA_DIR = SCRIPT_DIR / "data"
CKPT_DIR = SCRIPT_DIR / "checkpoints"
EXPORT_DIR = SCRIPT_DIR / "export"


def eval_model(model, eval_items: list[dict], label: str) -> dict:
    print(f"\n[Eval:{label}] Evaluating {len(eval_items)} held-out samples...")
    records = []
    for item in eval_items:
        t0 = time.perf_counter()
        out = model.generate(
            item["audio_path"],
            language=item["language"],
            system_prompt=item.get("system_prompt") or None,
            temperature=0.0,
            verbose=False,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        pred = (out.text if hasattr(out, "text") else str(out)).strip()
        err = error_rate(item["clean_text"], pred, item["language"])
        vocab_hit = None
        if item.get("target_vocab"):
            vocab_hit = item["target_vocab"].lower() in pred.lower()

        records.append({
            "id": item["id"],
            "source": item["source"],
            "language": item["language"],
            "raw_text": item["raw_text"],
            "clean_text": item["clean_text"],
            "pred": pred,
            "clean_err": round(err, 4),
            "filler_left": has_filler(pred, item["language"]),
            "vocab_hit": vocab_hit,
            "latency_ms": round(ms, 1),
        })

    by_source = {}
    for src in sorted({r["source"] for r in records}):
        sub = [r for r in records if r["source"] == src]
        entry = {
            "count": len(sub),
            "avg_clean_err": round(sum(r["clean_err"] for r in sub) / len(sub), 4),
            "filler_rate": round(sum(1 for r in sub if r["filler_left"]) / len(sub), 4),
            "avg_ms": round(sum(r["latency_ms"] for r in sub) / len(sub), 1),
        }
        vh = [r["vocab_hit"] for r in sub if r["vocab_hit"] is not None]
        if vh:
            entry["unseen_vocab_hit"] = f"{sum(vh)}/{len(vh)} ({100.0 * sum(vh) / len(vh):.1f}%)"
        by_source[src] = entry
        print(f"  {src:24s} -> {entry}")

    return {"label": label, "by_source": by_source, "records": records}


def fuse_lora_layers(decoder) -> int:
    fused = 0
    for name, module in decoder.named_modules():
        if isinstance(module, LoRALinear):
            parts = name.split(".")
            parent = decoder
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            fused_linear = module.fuse()
            setattr(parent, parts[-1], fused_linear)
            fused += 1
    return fused


def export_mlx_model(model, base_model_id: str, out_dir: Path, bits: int, eval_summary: dict) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer & config files from cached base repo
    base_path = Path(snapshot_download(base_model_id, allow_patterns=["*.json", "*.txt", "*.tiktoken", "merges.txt", "vocab.json"]))
    for f in base_path.iterdir():
        if f.is_file() and f.suffix in {".json", ".txt", ".tiktoken"} and not f.name.startswith("model.safetensors"):
            shutil.copy2(f, out_dir / f.name)

    if bits in (4, 8):
        print(f"[Export] Quantizing fused model to MLX {bits}-bit (group_size=64)...")
        nn.quantize(model.model, group_size=64, bits=bits)
        cfg_path = out_dir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["quantization"] = {"group_size": 64, "bits": bits}
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out_dir / "model.safetensors"), weights)

    readme = f"""---
library_name: mlx-audio
base_model: {base_model_id}
tags:
  - asr
  - speech-recognition
  - korean
  - english
  - mlx
  - idiolect
---

# Idiolect-ASR (Ko-En Single-Pass Refinement)

Fine-tuned from `{base_model_id}` to absorb LLM dictation refinement directly into ASR:
- Removes spoken fillers & stutters (Korean & English)
- Handles Ko-En code-switching + `vocab=` context biasing
- Supports optional `mode=structured` bullet/intent formatting via `system_prompt`
- Exported as MLX `{bits}-bit` for fast local Apple Silicon inference

## Held-Out Benchmark Summary
```json
{json.dumps(eval_summary, ensure_ascii=False, indent=2)}
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    size_mb = (out_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    print(f"[Export] Exported MLX {bits}-bit model ({size_mb:.1f} MB) -> {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="v0.1")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--use-dpo", action="store_true", help="Use DPO checkpoint if available")
    parser.add_argument("--bits", type=int, default=8, choices=[4, 8, 16])
    parser.add_argument("--hf-repo", default="", help="Optional Hugging Face repo id to upload (e.g. user/idiolect-asr-0.6b-koen-mlx)")
    args = parser.parse_args()

    manifest = json.loads((DATA_DIR / f"manifest_{args.scale}.json").read_text(encoding="utf-8"))
    sft_meta = json.loads((CKPT_DIR / f"sft_meta_{args.scale}.json").read_text(encoding="utf-8"))
    dpo_path = CKPT_DIR / f"dpo_lora_{args.scale}.safetensors"
    adapter_path = dpo_path if (args.use_dpo and dpo_path.exists()) else Path(sft_meta["adapter_path"])

    model = load_stt(args.model)

    ws_scale = sft_meta.get("warm_start_scale")
    if ws_scale:
        ws_meta = json.loads((CKPT_DIR / f"sft_meta_{ws_scale}.json").read_text(encoding="utf-8"))
        ws_cfg = dict(ws_meta["lora_config"])
        ws_cfg["dropout"] = 0.0
        linear_to_lora_layers(model.model, num_layers=len(model.model.layers), config=ws_cfg)
        model.model.load_weights(ws_meta["adapter_path"], strict=False)
        mx.eval(model.parameters())
        n_ws = fuse_lora_layers(model.model)
        mx.eval(model.parameters())
        print(f"[Export] Warm-start base '{ws_scale}' restored ({n_ws} LoRA layers fused).")

    base_label = f"baseline_{ws_scale}" if ws_scale else "baseline"
    base_eval = eval_model(model, manifest["eval"], label=base_label)

    lora_cfg = dict(sft_meta["lora_config"])
    lora_cfg["dropout"] = 0.0
    linear_to_lora_layers(model.model, num_layers=len(model.model.layers), config=lora_cfg)
    model.model.load_weights(str(adapter_path), strict=False)
    mx.eval(model.parameters())

    tag = "dpo" if adapter_path == dpo_path else "sft"
    tuned_eval = eval_model(model, manifest["eval"], label=tag)

    report = {"baseline": base_eval["by_source"], tag: tuned_eval["by_source"]}
    (EXPORT_DIR / f"eval_report_{args.scale}.json").parent.mkdir(parents=True, exist_ok=True)
    (EXPORT_DIR / f"eval_report_{args.scale}.json").write_text(
        json.dumps({"summary": report, "baseline": base_eval, tag: tuned_eval}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    n_fused = fuse_lora_layers(model.model)
    mx.eval(model.parameters())
    print(f"\n[Export] Fused {n_fused} LoRA layers into base weights.")

    suffix = f"{args.scale}-dpo" if tag == "dpo" else args.scale
    out_dir = EXPORT_DIR / f"idiolect-asr-0.6b-koen-{suffix}-{args.bits}bit"
    export_mlx_model(model, args.model, out_dir, args.bits, report)

    if args.hf_repo:
        print(f"[HF] Uploading {out_dir} -> https://huggingface.co/{args.hf_repo} ...")
        api = HfApi()
        api.create_repo(repo_id=args.hf_repo, exist_ok=True, repo_type="model")
        api.upload_folder(folder_path=str(out_dir), repo_id=args.hf_repo, repo_type="model")
        print(f"[HF] Upload complete: https://huggingface.co/{args.hf_repo}")


if __name__ == "__main__":
    main()
