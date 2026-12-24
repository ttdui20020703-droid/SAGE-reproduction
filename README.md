# SAGE 完整复现包

本分支存放完整复现 ZIP 的 48 个分卷，生成的 ZIP 大小为 282,846,122 字节。代码和实验结果也可在 [main 分支](https://github.com/ttdui20020703-droid/SAGE-reproduction) 浏览。

1. [下载本分支的全部文件](https://github.com/ttdui20020703-droid/SAGE-reproduction/archive/refs/heads/release-source-v1.zip) 并解压。
2. 在含 `restore_archive.py` 的目录运行 `python3 restore_archive.py`。Windows 可以使用 `py restore_archive.py`。
3. 打开新生成的 `SAGE-reproduction-ready.zip`。解压后可从项目根目录运行 `python SAGE_results/run_topk.py . --out reruns/topk-01`。重放需要 NumPy、PyTorch 和 scikit-learn。

还原工具使用 Python 标准库并逐块校验完整文件。ZIP 的 SHA-256 为 `9a54d9b00e151770d1e374658010230145638693def1df76601b311d79de8ffd`。
