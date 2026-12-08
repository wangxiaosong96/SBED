# GitHub 上传和实验归档

## 上传代码

解压后将文件按原有目录结构放到 SBED 仓库根目录。上传 `README.md`、`requirements.txt`、`src/`、`configs/`、`scripts/`、`docs/`、`reproducibility/` 和 `data/demo/`。`data/demo/` 是带标签的合成示例。先按根目录 README 跑通该示例。

## 生成真实记录和表格

1. 准备六个数据集的固定外层划分。每个划分目录包含 `train.csv`、`val.csv` 和 `test.csv`。C.6 的 Disjoint 划分还包含 `context.csv` 和 `supervision.csv`。归档实际的数据来源、分割策略、划分种子和文件。
2. 按 `reproducibility/split_catalog_template.csv` 登记这些目录。C.6 的 Disjoint 条目关联对应的 Shared 外层划分。脚本从实际边表计算各子集正负数量、比例、端点覆盖和 SHA-256。
3. 用固定划分复跑六个数据集，并归档每次运行的配置、种子和指标。C8 在 MovieLens-1M 和 Amazon-Book 上测量五种方法，每种五次。每次启动独立进程，使用同一 CUDA 设备口径、外层划分和配对种子。SBED 自动保存计时和内存。其他四种方法在各自的训练入口调用相同测量接口。
4. 按 `reproducibility/run_catalog_template.csv` 登记实际 JSON 日志。将 C8 对应的行标为 `include_c8=1`。在仓库根目录执行以下命令。

```bash
python -m scripts.export_release \
  --split-catalog reproducibility/split_catalog.csv \
  --run-catalog reproducibility/run_catalog.csv \
  --out-dir reproducibility
```

确认 `release_status.json` 中的归档状态。C8 齐全时，脚本输出横表 `table_c8.csv`、未舍入统计量 `table_c8_statistics.csv` 和环境记录 `table_c8_environment.json`。在同一仓库归档原始日志、种子、固定划分和导出文件，再引用包含它们的 GitHub 固定提交。

详细字段、实测口径与外部基线适配见[归档说明](../reproducibility/README.md)。论文更新句子见[论文替换稿](manuscript_replacement.md)。Figure 6 和 C7 的复跑命令见[近似审计说明](../README_Figure6_zh.md)。
