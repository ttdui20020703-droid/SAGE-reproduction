"""Cache CodeLlama last-token features. Run from the SAGE repository."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

repo = Path.cwd()
sys.path.insert(0, str(repo))
from utils.feature_extractor import FeatureExtractor

parser = argparse.ArgumentParser()
parser.add_argument("--pilot", action="store_true", help="Run eight training samples spanning input lengths")
args = parser.parse_args()
revision = "6c284d1468fe6c413cf56183e69b194dcfa27fe6"
name = "codellama/CodeLlama-7b-hf"
options = dict(revision=revision, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(name, **options)
prompt = json.loads((repo / "configs/bigvul_config.json").read_text())["prompt_template"]
layers = [4, 6, 8]
keys = [f"layer_{i}_last_token" for i in layers]
model = None
start = time.monotonic()
for split in (["train"] if args.pilot else ["train", "valid"]):
    path = repo / "data/bigvul_stage2" / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    lengths = [len(tokenizer(prompt.replace("{code}", r["processed_func"]))["input_ids"]) for r in rows]
    order = range(len(rows))
    if args.pilot:
        by_length = sorted(order, key=lambda i: lengths[i])
        order = [by_length[i] for i in np.linspace(0, len(rows)-1, 8, dtype=int)]
    out = repo / "outputs/bigvul_stage2/fp16_4096_layers_4_6_8" / split
    out.mkdir(parents=True, exist_ok=True)
    for step, idx in enumerate(order, 1):
        row = rows[idx]
        dest = out / f"{row['id']}.npz"
        length = min(lengths[idx], 4096)
        print(f"{split} {step}/{len(order)}  id={row['id']}  tokens={length}", flush=True)
        if not dest.exists():
            if model is None:
                model = AutoModel.from_pretrained(name, torch_dtype=torch.float16,
                    device_map={"": "mps"}, low_cpu_mem_usage=True, **options).eval()
                model.config.use_cache = False
                extractor = FeatureExtractor(model, tokenizer, layers, "last_token", prompt, "causal_lm")
            features = extractor.extract_from_text(row["processed_func"], max_length=4096)
            if not all(features[k].shape == (4096,) and np.isfinite(features[k]).all() for k in keys):
                raise ValueError(f"Invalid features: {dest.name}")
            temp = dest.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez(stream, id=row["id"], target=row["target"], tokens=length, **features)
            temp.replace(dest)
        with np.load(dest) as saved:
            assert int(saved["id"]) == row["id"] and int(saved["target"]) == row["target"] and int(saved["tokens"]) == length
            assert all(saved[k].shape == (4096,) and np.isfinite(saved[k]).all() for k in keys)
    print(f"{split}: {len(order)}/{len(order)} verified", flush=True)
print(f"Elapsed: {time.monotonic()-start:.1f}s")
