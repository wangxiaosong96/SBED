# SBED Appendix C.6 上传与改稿

## 上传到现有 SBED 仓库

1. 把 ZIP 解压，把其中的 `scripts/`、`docs/` 和 `reproducibility/` 合并到 SBED 仓库根目录。打开 GitHub 后应能直接看到 `reproducibility/disjoint_split_manifest.csv`。
2. 查看 `reproducibility/c6_release_status.json` 的已核实运行数和 `table_c5_new_reference.csv` 的实验范围。`c6_run_plan.csv` 是固定运行计划，逐次实测结果在 `c6_per_run_metrics.csv`。
3. 提交后，使用对应 commit 的 `reproducibility/` 永久链接。MovieLens-1M 提交逐行划分索引、生成脚本和校验值。索引只包含 `ratings.dat` 行号与所属集合。读者从官方数据在本地生成带端点和符号的划分文件与预测。运行命令见 `reproducibility/README.md`。

有本地 Git 仓库时，可以在确认待提交文件后使用下面的命令。

```text
git add scripts/run_c6.py docs/SBED_C6_Upload_zh.md reproducibility/
git diff --cached --stat
git commit -m "Archive Appendix C.6 reproducibility materials"
git push
git rev-parse HEAD
```

## 第 37 页 C.6

把原文中声称所有逐边文件都已经发布的句子换成下面这段。采用这批新结果时，更新 Table C5 以及正文中引用同一组数值的句子。将该实验说明为基于公开数据重新生成固定划分的核查，避免读者把新旧两批 Shared 结果视为同一组运行。

> We generated new fixed outer splits from the public Review and MovieLens-1M sources for the structural-context audit. Edges were first reserved to ensure endpoint coverage. The remaining edges were used to construct sign-stratified validation and test sets, targeting an outer 80:10:10 ratio. Within each outer training set, we reserved context edges to cover all training endpoints and assigned the remaining edges by sign to target a 1:1 context-to-supervision ratio. The Shared and Disjoint protocols used identical outer training, validation, and test files. The Disjoint protocol used only structural-context edges for preprocessing and only supervision edges for the classification loss and class weights. The split identifiers, seeds, counts by sign, realized ratios, and file checksums are provided in `reproducibility/disjoint_split_manifest.csv`. The release archives the Review edge-level splits and run predictions. It also archives the MovieLens-1M partition assignments by source row. The released script reconstructs the full MovieLens-1M splits from the official GroupLens archive.

这批文件包含 Review 的 20 次已完成运行。MovieLens-1M 已生成并校验了 Shared 和 Disjoint 划分，其完整成对训练待完成。当前可把新 Table C5 限定为 Review，并在 MovieLens-1M 的两种协议各得到五对结果后扩充表格。通用说明如下。

> For each reported dataset and protocol, SBED and its w/o EC variant used five matched model, forest, and SVD seed sets on the same fixed split. We selected checkpoints by validation ROC-AUC, computed test ROC-AUC from continuous positive-sign scores, and used a threshold of 0.5 for Macro-F1. We report the mean and sample standard deviation and the paired Full-minus-w/o-EC difference with a two-sided 95% Student t interval.

## 当前可用的 Table C5

**Table C5. Effect of equilibrium compatibility on Review under Shared and Disjoint structural-context protocols.**

| Protocol | Metric | SBED | SBED w/o EC | Paired Δ [95% CI] |
| --- | --- | ---: | ---: | ---: |
| Shared | ROC-AUC | 0.7429 ± 0.0094 | 0.7405 ± 0.0107 | +0.0024 [−0.0025, +0.0072] |
| Shared | Macro-F1 | 0.6771 ± 0.0250 | 0.6781 ± 0.0256 | −0.0010 [−0.0090, +0.0070] |
| Disjoint | ROC-AUC | 0.6606 ± 0.0106 | 0.6607 ± 0.0104 | −0.0002 [−0.0007, +0.0003] |
| Disjoint | Macro-F1 | 0.6129 ± 0.0122 | 0.6129 ± 0.0122 | 0.0000 [0.0000, 0.0000] |

均值、样本 SD 和配对区间均从五次实际运行计算。Disjoint 的 Macro-F1 差值在五次运行中均为 0。可在表后加下面这两句。

> On Review, the estimated ROC-AUC difference between SBED and w/o EC was small under both protocols, and both paired confidence intervals included zero. The two variants yielded identical Macro-F1 values in all five disjoint repetitions.

## Data Availability

提交文件后使用下面的表述，并将仓库根链接换成包含该批文件的固定提交链接。

> The SBED implementation and Appendix C.6 reproducibility materials are available in the SBED repository. These materials include the fixed-split generation script, split and run manifests, resolved configurations, and validated per-run metrics. The repository archives the Review edge-level splits and predictions and the MovieLens-1M split membership index. The full MovieLens-1M splits and predictions can be regenerated locally from the official GroupLens archive with the released scripts.

**结果范围。** 这次运行对应 Appendix C.6 和 Table C5。主结果表、四配置比较、Figure 6 以及效率表分别需要各自实验的原始记录或复跑结果。
