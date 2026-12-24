# Complete SAGE reproduction bundle

[Download all 48 parts in one ZIP](https://github.com/ttdui20020703-droid/SAGE-reproduction/archive/refs/heads/release-source-v1.zip). To browse the code, figures and evaluation tables online, visit the [main branch](https://github.com/ttdui20020703-droid/SAGE-reproduction).

1. Extract the downloaded ZIP and open the directory containing `restore_archive.py`.
2. Run `python3 restore_archive.py` (or `py restore_archive.py` on Windows). This step uses only the Python standard library.
3. Open the resulting `SAGE-reproduction-ready.zip`. It includes 882 files covering the original code, reduced BigVul data, cached representations, four SAE checkpoints, archived predictions and evaluation results.

The restored ZIP contains 282,845,904 bytes. Its SHA-256 is `c397d26ec2ac02c809865a300c653f498af9074a979ee7420045a9c6094fb810`. The restoration script verifies that checksum and checks every ZIP entry before reporting success.
