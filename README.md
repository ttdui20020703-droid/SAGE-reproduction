# SAGE reproduction on BigVul

This repository reproduces a reduced-scale SAGE experiment. A sparse autoencoder (SAE) classifies functions using frozen CodeLlama-7B representations. We evaluate how retaining 220 of the SAE's 4,096 features affects ranking and classification on the same validation functions. The implementation builds on [BDS-SDU/SAGE](https://github.com/BDS-SDU/SAGE/tree/e04483f049c4ee6d783d96d9dbe1e2a1d53adff9). See the [upstream documentation](README.upstream.md) and [MIT license](LICENSE).

[Download the final reproduction report (Word)](reports/SAGE_Reproduction_Report_Final.docx)

## Download the experiment

[Download the complete bundle (about 270 MiB)](https://github.com/ttdui20020703-droid/SAGE-reproduction/archive/refs/heads/release-source-v1.zip). Extract the download and run `python3 restore_archive.py` in the directory containing that script. On Windows, use `py restore_archive.py`. The script verifies the checksum and writes `SAGE-reproduction-ready.zip`, which contains the code, data, cached features, all four SAE checkpoints, predictions, tables and figures.

## Validation results

The training set contains 512 functions and the validation set contains 256. Each split has equal numbers of vulnerable and non-vulnerable functions. The pruning experiment uses the last-token representation from layer 6, with inputs capped at 4,096 tokens. The separate 64-function pilot uses a 512-token limit.

| Method | ROC-AUC | MCC at threshold 0.5 | MCC at training-calibrated threshold |
|---|---:|---:|---:|
| Full supervised SAE | 0.8739 | 0.6732 | 0.6739 |
| Single ranking, top 220 | 0.8723 | 0.0000 | 0.5940 |
| Frequency ranking, top 220 (mean of 3 resampling seeds) | 0.8722 | 0.0000 | 0.6240 |
| Random selection, 220 features (mean of 50 subsets) | 0.8711 | 0.5963 | 0.6252 |

Single ranking retained nearly the full model's ROC-AUC, but at the original threshold it classified all 256 validation functions as vulnerable. Every row uses the SAE trained with seed 42. Seeds 42, 43 and 44 control resampling for frequency ranking. The calibration thresholds were selected on the training set. See the [271 individual evaluations](SAGE_results/topk_runs.csv) and the [summary across five feature counts](SAGE_results/topk_summary.csv).

## Replay the evaluation

Install Python 3, NumPy, PyTorch and scikit-learn. From the root of the extracted experiment, run the following command with a fresh output directory. It uses the archived features and checkpoint on CPU.

```bash
python SAGE_results/run_topk.py . --out reruns/topk-01
```

From a Git clone, you can pass the restored ZIP directly to the script in place of `.`. The two width-4,096 checkpoints, about 128 MiB each, are in the complete bundle. To retrain from the caches in a clone, expand the six files under `feature-cache/` into the repository root, then run `python scripts/width4096.py`. It writes new weights and predictions under `scripts/width4096_seed42/`. The [run metadata](SAGE_results/run_metadata.json) records the archived environment.

## Repository contents

| Path | Contents |
|---|---|
| `SAE/`, `utils/`, `configs/` | Model implementation, utilities and configuration |
| `scripts/` | Feature extraction, pilot evaluation, supervision comparisons, sparsity and width experiments |
| `data/` | BigVul subsets with function IDs, commits, labels and source code |
| `feature-cache/` | Six archives on the main branch that expand into `outputs/`; the complete bundle already contains the extracted features |
| `outputs/` | Archived checkpoints, predictions and metrics |
| `SAGE_results/` | Pruning script, per-run results, feature selections and four figures |

The code samples come from [BigVul](https://huggingface.co/datasets/bstee615/bigvul). To repeat feature extraction, the [Stage 2 script](scripts/extract_stage2.py) uses a locally cached CodeLlama-7B revision and Apple MPS. The distributed weights are SAE checkpoints.

## Verification and provenance

The original reproduction archive has SHA-256 `76a0cfd847a10fe46767d109cd051dd8822e584bcdd8bdd71c602de63ab2b33a`. Packaging replaced machine-specific paths, added directory input to the pruning script and retained the archived result tables. This repository covers the reproduction and pruning baselines.

All 271 evaluations were replayed with Python 3.13.5, PyTorch 2.15.0, NumPy 2.1.3 and scikit-learn 1.6.1. For 270 runs, every field matched the archive. For random selection at K = 32, repeat 9, ROC-AUC was 0.84320068359375 on replay versus 0.84326171875 in the archive, a difference of 0.00006103515625. All other fields in that run matched. All top-220 results, selected features and stability values matched.
