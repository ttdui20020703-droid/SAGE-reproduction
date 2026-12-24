# SAGE Stage 2 — continuation results

## Run status
This bundle contains 271 newly executed evaluations using the actual supplied BigVul features and saved supervised SAE (width 4096, layer 6, training seed 42).
The supplied full-model reference was verified: ROC-AUC 0.8739013672, MCC 0.6731841820 at probability > 0.5. Maximum absolute difference from the archived prediction probabilities is 2.3842e-7 (floating-point rounding).

## Re-run
From the extracted continuation directory:
    python run_topk.py "/path/to/SAGE-reproduction(1).zip" --out rerun_results

Dependencies: numpy, torch, scikit-learn. The original archive is required; no LLM download or new feature extraction is needed. Original files are never modified.
Outputs: topk_runs.csv (271 rows), topk_summary.csv, selected_features.csv, selection_stability.csv, run_metadata.json. The included PNGs visualize the measured results.

## Method
512 balanced training samples and 256 balanced validation samples, no overlap in IDs, commit IDs or exact code text. Encode with the original supervised checkpoint. Keep classifier weights and bias fixed, set unselected latent coordinates to zero. Single-ranking: select features with both higher activation frequency and higher mean activation in vulnerable vs. non-vulnerable training samples, sort descending by vulnerable mean activation. This is an explicit operationalization of the earlier qualitative rule, not a claim to replicate the paper's exact filter. Frequency ranking: sample half of each training class with replacement, 20 times, select top K each time, rank by selection count then average selected rank. Three resampling seeds (42,43,44) on the same trained checkpoint. Random: 50 uniform subsets per K from all 4096 latent features. K=16,32,64,128,220. All methods evaluated with threshold 0.5 and an additional threshold selected on the original training samples by maximizing MCC over a fixed probability grid (0.1–0.9 plus 0.5). No validation labels were used in this script to choose thresholds or features. Calibration is in-sample, not an independent calibration split.

## Main results
At K=220 (5.3711% retained; 94.6289% removed):
- Full: AUC 0.8739, fixed MCC 0.6732, train-calibrated MCC 0.6739.
- Single: AUC 0.8723, fixed MCC 0, train-calibrated MCC 0.5940.
- Frequency: AUC 0.8722, fixed MCC 0, train-calibrated MCC 0.6240 ± 0.0128 (3 resampling seeds).
- Random: AUC 0.8711, fixed MCC 0.5963 ± 0.0732, train-calibrated MCC 0.6252 ± 0.0408 (50 subsets).
- Frequency pairwise feature-set Jaccard overlap: 0.9673.
For the single-ranking Top-220 run, the fixed 0.5 cutoff predicts all 256 samples positive. This explains MCC=0 despite strong ranking performance. Training-based threshold calibration improves it but does not outperform the full model or the random subset mean.
The reduced feature set retains strong AUC but this does not demonstrate improved classification or paper-scale compression.

## Limitations / remaining
The archive contains only seed 42 trained checkpoints; seeds 43 and 44 here are **resampling seeds**, not separately trained SAE checkpoints. No independent test split is included, and the supplied validation set was used in previous exploratory work. No independent generalization or statistical superiority is established. Further work: independently trained seed 43/44 checkpoints, a genuinely untouched test set (including cached features), and exact paper-scale settings if required. This is a reduced-scale extension, not full reproduction of the published SAGE benchmark. The random baseline is competitive; do not claim the proposed frequency ranking outperforms random.
