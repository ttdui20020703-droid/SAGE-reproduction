"""Compare classification gradients with a detached encoder on cached pilot features."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "SAE"))
from gather_train import SAEClassifierMultiTask

torch.set_num_threads(2)
with np.load(repo / "outputs/bigvul_pilot/pilot64.npz") as data:
    x = torch.tensor(data["layer_6_last_token"], dtype=torch.float32)
    y = torch.tensor(data["target"], dtype=torch.long)
    ids = data["id"]
splits = list(StratifiedKFold(4, shuffle=True, random_state=42).split(ids, y))
records = []
for mode in ("unsupervised", "supervised"):
    preds = np.full(len(ids), -1)
    for fold, (train, valid) in enumerate(splits, start=1):
        torch.manual_seed(42)
        model = SAEClassifierMultiTask(4096, 256, l0_coef=1.0)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        rng = np.random.default_rng(42)
        for epoch in range(10):
            for batch in np.array_split(rng.permutation(train), 3):
                logits, recon, z, sparse = model(x[batch])
                if mode == "unsupervised":
                    logits = model.classifier(z.detach())
                loss = F.mse_loss(recon, x[batch]) + 0.5 * sparse + F.cross_entropy(logits, y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            preds[valid] = model(x[valid])[0].argmax(1).numpy()
        records.extend((mode, fold, ids[i], int(y[i]), preds[i]) for i in valid)
    print(mode, 'MCC/P/R:', *(round(float(metric(y, preds)), 4) for metric in
          (matthews_corrcoef, precision_score, recall_score)), flush=True)
output = Path(__file__).with_name('sae_pilot_predictions.csv')
with output.open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['model', 'fold', 'id', 'target', 'prediction'])
    writer.writerows(records)
