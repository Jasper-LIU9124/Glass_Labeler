# Weights directory

Place your **SAM 3** checkpoint here as `sam3.pt`, or pass `--model` / `--sam3_model` pointing to any path.

The GUI scripts try to download a compatible checkpoint when the file is missing (network required). Community mirrors are referenced in the code; always verify checksums for your security policy.

See [REFERENCES.md](../REFERENCES.md) for upstream SAM3 / Ultralytics documentation.

---

在此目录放置 **SAM 3** 权重文件并命名为 `sam3.pt`，或通过命令行 `--model` / `--sam3_model` 指定任意路径。

若本地无权重且环境可联网，脚本会尝试自动下载；请参阅仓库根目录 [REFERENCES.md](../REFERENCES.md) 了解上游文档与许可。
