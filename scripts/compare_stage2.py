"""Stage 2, fixed layer 6 and 256 SAE units. Run with the base Python environment."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, matthews_corrcoef, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]
out = Path(__file__).resolve().parent / "stage2_results"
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
linear = make_pipeline(StandardScaler(), LogisticRegression(C=1,solver="liblinear",random_state=42,max_iter=1000))
linear.fit(x.numpy(),y.numpy())
scores = {"linear": linear.predict_proba(v.numpy())[:,1]}
for mode in ("unsupervised","supervised"):
    torch.manual_seed(42)
    model = SAEClassifierMultiTask(4096,256,l0_coef=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(42)
    for epoch in range(10):
        for batch in np.array_split(rng.permutation(len(y)),32):
            logits,recon,z,sparse = model(x[batch])
            if mode == "unsupervised":
                logits = model.classifier(z.detach())
            loss = F.mse_loss(recon,x[batch]) + 0.5*sparse + F.cross_entropy(logits,y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        scores[mode] = model(v)[0].softmax(1)[:,1].numpy()
    torch.save(model.state_dict(),out/f"{mode}.pt")

metrics = {}
with (out/"predictions.csv").open("w",newline="") as stream:
    w = csv.writer(stream)
    w.writerow(["model","id","target","probability","prediction"])
    for name,s in scores.items():
        pred = (s>0.5).astype(int)
        tn,fp,fn,tp = confusion_matrix(t,pred).ravel().tolist()
        metrics[name] = dict(MCC=matthews_corrcoef(t,pred),precision=precision_score(t,pred),recall=recall_score(t,pred),TN=tn,FP=fp,FN=fn,TP=tp)
        w.writerows((name,r["id"],r["target"],float(p),int(k)) for r,p,k in zip(valid,s,pred))
(out/"metrics.json").write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))
