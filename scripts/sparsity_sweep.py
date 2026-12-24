"""Stage 2, fixed layer 6 and 256 SAE units. Run with the base Python environment."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix, matthews_corrcoef, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]
out = Path(__file__).resolve().parent / "sparsity_results"
out.mkdir(exist_ok=True)
os.environ["SAE_MODEL_NAME"] = "codellama-7b"
os.environ["SAE_RESULT_BASE"] = str(out)
sys.path.insert(0, str(root / "SAE"))
from gather_train import SAEClassifierMultiTask

def read_split(split):
    rows = [json.loads(s) for s in (root / "data/bigvul_stage2" / f"{split}.jsonl").read_text().splitlines()]
    features = []
    for row in rows:
        path = root / "outputs/bigvul_stage2/fp16_4096_layers_4_6_8" / split / f"{row['id']}.npz"
        with np.load(path) as f:
            assert int(f["id"]) == row["id"] and int(f["target"]) == row["target"]
            for layer in [4, 6, 8]:
                v = f[f"layer_{layer}_last_token"]
                assert v.shape == (4096,) and np.isfinite(v).all()
                if layer == 6:
                    features.append(v)
    return torch.tensor(np.stack(features), dtype=torch.float32), torch.tensor([r["target"] for r in rows]), rows

torch.set_num_threads(2)
x,y,train = read_split("train")
v,t,valid = read_split("valid")
assert len(train)==512 and len(valid)==256
for col in ["id", "commit_id"]:
    assert {r[col] for r in train}.isdisjoint(r[col] for r in valid)

summary = []
predictions = []
for weight in (0.5, 0.05, 0.0):
    torch.manual_seed(42)
    model = SAEClassifierMultiTask(4096, 256, l0_coef=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(42)
    for epoch in range(10):
        for batch in np.array_split(rng.permutation(len(y)), 32):
            _, reconstruction, latent, sparse = model(x[batch])
            logits = model.classifier(latent.detach())
            loss = F.mse_loss(reconstruction, x[batch]) + weight * sparse + F.cross_entropy(logits, y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits, _, latent, _ = model(v)
        scores = logits.softmax(1)[:, 1].numpy()
        zero = (latent == 0).all(dim=1).numpy()
        train_zero = int((model.sae.encode(x) == 0).all(dim=1).sum())
    pred = scores > 0.5
    tn, fp, fn, tp = confusion_matrix(t, pred).ravel().tolist()
    if weight == 0.5:
        original = root / "outputs/bigvul_stage2/stage2_results/predictions.csv"
        with original.open() as stream:
            previous = {int(r["id"]): float(r["probability"]) for r in csv.DictReader(stream) if r["model"] == "unsupervised"}
        np.testing.assert_allclose(scores, [previous[r["id"]] for r in valid], atol=1e-6, rtol=0)
    record = dict(weight=weight, train_zero=train_zero, valid_zero=int(zero.sum()), auc=roc_auc_score(t,scores), mcc=matthews_corrcoef(t,pred), tp=tp, fp=fp)
    summary.append(record)
    print(record, flush=True)
    predictions.extend((weight,r["id"],r["target"],float(s),int(z)) for r,s,z in zip(valid,scores,zero))
with (out/"summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)
with (out/"predictions.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["weight","id","target","score","all_zero"])
    writer.writerows(predictions)
