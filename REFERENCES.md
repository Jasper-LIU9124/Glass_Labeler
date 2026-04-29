# Third-party references / 第三方引用

This toolkit builds on **Ultralytics SAM** (including SAM 3-style workflows: text prompts, video semantics, and checkpoints commonly distributed as `sam3.pt`). It is **not** affiliated with Meta’s original SAM paper series unless you explicitly add those models; the code paths here follow the Ultralytics API.

## English

- [Ultralytics SAM documentation](https://docs.ultralytics.com/models/sam/) — installation, `SAM` class, predict/track APIs.
- [Ultralytics repository](https://github.com/ultralytics/ultralytics) — license: AGPL-3.0 (verify compatibility before redistributing combined works).
- Example public weight hosting used as fallback in scripts: [Hugging Face — 1038lab/sam3](https://huggingface.co/1038lab/sam3) — **not** maintained by this repo; use at your own discretion.

When you publish work that uses this repo, please cite **Ultralytics** and the **SAM3 checkpoint** source you actually used, plus this toolkit if helpful.

## 中文

- 本仓库脚本通过 **Ultralytics** 提供的 `SAM` / 视频语义等接口使用 **SAM 3** 类权重（常见文件名为 `sam3.pt`），请参阅 [Ultralytics SAM 文档](https://docs.ultralytics.com/models/sam/)。
- Ultralytics 主仓库许可为 **AGPL-3.0**，若你将本工具与 Ultralytics 一并分发或提供网络服务，请自行评估合规性。
- 脚本中的备用下载链接指向社区权重（如 Hugging Face 上的 `1038lab/sam3`），**非本仓库维护**，使用前请核对来源与完整性。

## Suggested citation / 建议引用格式

```bibtex
@software{glass_sam3_labeling,
  title = {glass_sam3_labeling: Interactive glass mask labeling with SAM3},
  year = {2026},
  url = {https://github.com/YOUR_ORG/glass_sam3_labeling}
}
```

Replace the URL with your actual GitHub repository after you publish it.
