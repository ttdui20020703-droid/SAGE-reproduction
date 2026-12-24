"""Extract last-token features for the 64-sample BigVul pilot on Apple Silicon."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

repo = Path.cwd()
sys.path.insert(0, str(repo))
from utils.feature_extractor import FeatureExtractor

layers = [4, 6, 8]
keys = [f"layer_{i}_last_token" for i in layers]
rows = [json.loads(line) for line in (repo / "data/bigvul_pilot/train.jsonl").read_text().splitlines()]
ids = [int(row["id"]) for row in rows]
assert len(rows) == len(set(ids)) == 64
out = repo / "outputs/bigvul_pilot"
cache = out / "fp16_512_layers_4_6_8"
cache.mkdir(parents=True, exist_ok=True)
revision = "6c284d1468fe6c413cf56183e69b194dcfa27fe6"
model_id = "codellama/CodeLlama-7b-hf"
prompt = json.loads((repo / "configs/bigvul_config.json").read_text())["prompt_template"]

def save(path, **values):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **values)
    os.replace(temp, path)

def checked(path, row):
    with np.load(path) as f:
        assert int(f["id"]) == row["id"] and int(f["target"]) == row["target"]
        vectors = {k: f[k] for k in keys}
    assert all(v.shape == (4096,) and np.isfinite(v).all() for v in vectors.values())
    return vectors

extractor = None
features = []
first = min(rows, key=lambda r: len(r["processed_func"]))
for i, row in enumerate(rows, 1):
    path = cache / f"{row['id']}.npz"
    previous = out / "one_sample.npz"
    if row == first and previous.exists() and not path.exists():
        save(path, id=row["id"], target=row["target"], **checked(previous, row))
    if not path.exists():
        if extractor is None:
            print("Loading CodeLlama-7B from the local cache...", flush=True)
            options = dict(revision=revision, local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
            model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16,
                device_map={"": "mps"}, low_cpu_mem_usage=True, **options).eval()
            model.config.use_cache = False
            extractor = FeatureExtractor(model, tokenizer, layer_indices=layers,
                extraction_mode="last_token", prompt_template=prompt, model_type="causal_lm")
        vectors = extractor.extract_from_text(row["processed_func"], max_length=512)
        if not all(np.isfinite(vectors[k]).all() and vectors[k].shape == (4096,) for k in keys):
            raise ValueError(f"Invalid features for sample {row['id']}")
        save(path, id=row["id"], target=row["target"], **vectors)
    features.append(checked(path, row))
    print(f"{i}/64  id={row['id']}", flush=True)

result = out / "pilot64.npz"
save(result, id=ids, target=[row["target"] for row in rows],
     **{k: np.stack([f[k] for f in features]) for k in keys})
with np.load(result) as f:
    for k in keys:
        print(k, f[k].shape)
print("Extracted all 64 pilot samples:", result)
