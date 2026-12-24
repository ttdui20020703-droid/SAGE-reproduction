# SAGE 小规模复现 · BigVul

使用冻结的 CodeLlama-7B 提取函数表示，在 BigVul 上训练稀疏自编码器（SAE），并检验裁剪到 220 个特征后排序能力和分类性能如何变化。本仓库整理自 `SAGE-reproduction 2.zip`。原代码来自 [BDS-SDU/SAGE](https://github.com/BDS-SDU/SAGE/tree/e04483f049c4ee6d783d96d9dbe1e2a1d53adff9)，保留了[上游说明](README.upstream.md)和 [MIT 许可证](LICENSE)。

## 下载完整复现包

[下载完整分卷包（约 270 MiB）](https://github.com/ttdui20020703-droid/SAGE-reproduction/archive/refs/heads/release-source-v1.zip)。解压后在含 `restore_archive.py` 的目录运行 `python3 restore_archive.py`，即可生成 `SAGE-reproduction-ready.zip`。脚本只使用 Python 标准库，在本地组装 48 个分卷并校验 SHA-256。生成的 ZIP 包含代码、数据、缓存特征、图表及四份 SAE 检查点。

## 实验范围

Stage 2 使用 512 条训练函数和 256 条验证函数，两个集合内正负样本各占一半。提取脚本将输入限制为 4096 tokens，剪枝实验使用第 6 层最后一个 token 的表示和宽度 4096 的监督 SAE。另附的 64 条 Pilot 使用 512 tokens。

| 验证集方法 | AUC | MCC，固定阈值 0.5 | MCC，训练集校准阈值 |
|---|---:|---:|---:|
| 完整监督 SAE | 0.8739 | 0.6732 | 0.6739 |
| 单次排序 Top-220 | 0.8723 | 0.0000 | 0.5940 |
| 频率筛选 Top-220，3 个重采样种子的均值 | 0.8722 | 0.0000 | 0.6240 |
| 随机 Top-220，50 个子集的均值 | 0.8711 | 0.5963 | 0.6252 |

单次排序在固定阈值下将 256 条验证函数全部判为正类。表中所有行共用训练种子 42 的检查点。频率筛选中的 42、43、44 仅控制训练样本重采样。阈值在训练集上选择，这些数字只描述本验证集。[逐次运行](SAGE_results/topk_runs.csv)和[汇总表](SAGE_results/topk_summary.csv)给出了全部五个 K 值的结果。

## 重放剪枝对照

完整附件 `SAGE-reproduction-ready.zip` 可以直接供脚本读取，也可以解压后从其根目录运行。两份宽度 4096 的原始检查点分别约 128 MiB，随完整分卷包分发。`main` 分支单独提供样本、六个特征缓存压缩包、两份宽度 256 的检查点及历史结果。

使用 Python 3 和已安装的 NumPy、PyTorch、scikit-learn，从项目根目录执行以下命令。该步骤使用 CPU 和已有特征，无需下载 CodeLlama。选用新的输出目录以保留历史结果。

```bash
python SAGE_results/run_topk.py . --out reruns/topk-01
```

从 Git 克隆启动时，可直接将命令中的 `.` 换成还原得到的完整 ZIP 路径。若在克隆目录中使用缓存特征，先在仓库根目录执行 `for f in feature-cache/*.zip; do unzip -n "$f"; done`（macOS/Linux）。若需从缓存特征重新训练宽度 4096 的模型，运行 `python scripts/width4096.py`，新训练的权重和预测保存在 `scripts/width4096_seed42/`。归档环境的包版本见 [run_metadata.json](SAGE_results/run_metadata.json)。

## 文件

| 路径 | 内容 |
|---|---|
| `SAE/`、`utils/`、`configs/` | SAGE 模型、工具和配置 |
| `scripts/` | 表示提取、Pilot、监督与非监督对照、稀疏性及宽度实验 |
| `data/` | 本次复现使用的 BigVul 子集，含样本 ID、commit、标签和函数 |
| `feature-cache/` | 训练、验证和 Pilot 特征缓存；解压后恢复 `outputs/` 的目录结构 |
| `outputs/` | 已训练权重、预测和汇总指标 |
| `SAGE_results/` | 271 次完整模型和剪枝对照、选中特征及图表 |

原始 BigVul 数据来源见[数据集页面](https://huggingface.co/datasets/bstee615/bigvul)。CodeLlama 权重需自行取得；重新提取 Stage 2 特征使用本地已缓存的模型版本和 Apple MPS，细节见 [extract_stage2.py](scripts/extract_stage2.py)。

归档来源 SHA-256 为 `76a0cfd847a10fe46767d109cd051dd8822e584bcdd8bdd71c602de63ab2b33a`。整理时将机器专用的脚本路径改为仓库相对路径，为剪枝脚本增加了解压目录输入，并保留了原始结果。恢复包中同名剪枝对照只计一次。独立测试、SA-SAGE 与 HNS 属于另行整理的实验。

## 发布前重放核对

在 Python 3.13.5、PyTorch 2.15.0、NumPy 2.1.3 和 scikit-learn 1.6.1 环境重放了全部 271 次对照。逐行核对结果，270 行所有字段与归档一致。随机筛选 K=32、repeat=9 的 AUC 从归档的 0.84326171875 变为 0.84320068359375，相差 0.00006103515625；该行其他字段一致。全部 Top-220 结果、选中特征和稳定性表与归档一致。仓库内的 CSV 保留归档值。
