# GitHub上传与实际使用说明

## 这个包是什么

这是根据SBED稿件及SigFJProp公开v1.0整理的新参考实现，包含可运行训练、推理、数据划分、森林估计、分区Top-K、消融和Figure 6核验流程。它不是找回的历史实验源码，不能直接声明已复现原稿表2或图6。

包中没有六个真实基准的数据、历史划分或历史日志。`data/demo`以及`validation`中的示例仅用于工程核验。六个数据集的YAML来自当前稿件的参考超参数；缺失的具体实现选择已在方法文档中公开。

## 上传方式

1. 解压代码包，打开`SBED_GitHub`文件夹。
2. 将该文件夹内部的README、src、configs、docs、tests、scripts、data/demo、third_party、validation及项目配置一起放到你的SBED仓库根目录。不要只上传README，也不要把原版SigFJProp改个文件夹名当作SBED实现。
3. 保留UPSTREAM.md、THIRD_PARTY_NOTICES.md和来源清单，说明继承与修改。包没有执行任何GitHub发布操作；请在确认实际内容后自行上传。
4. 在干净Python环境按README安装，先运行合成示例和测试。需要英文安装说明见根目录README。

## 导入你的真实数据

每个数据集准备含`user,item,sign`的CSV，sign只能为1或-1。如果实际文件来自别人的处理版，文档中写明那个处理版的仓库、版本和文件名，不要改写为自行从原始数据库重建。

```bash
sbed prepare --input data/raw/review.csv --out-dir data/processed/review/split_00 --seed 17
sbed validate --split-dir data/processed/review/split_00
sbed train --config configs/review.yaml
```

上述prepare使用新公开的覆盖优先划分算法。已有论文实际划分时，优先提供那些固定文件，并用validate检查；不要重新生成划分后仍称为原来的实验。若修正划分或模型逻辑，受影响的方法必须按新协议重跑。

## 审稿人要求还需要你补什么

| 审稿要求 | 本包已提供 | 仍需真实材料 |
| --- | --- | --- |
| 可执行实现 | 训练、预测和测试代码 | 与实际历史源码比较，或明确采用新版本重新实验 |
| 森林采样器 | 未稀疏估计、独立种子、分区选择 | 真实数据上的采样/近似结果 |
| 固定划分 | 生成、加载和校验工具；固定合成示例 | 六数据集实际固定划分 |
| 配置和种子 | YAML及逐角色记录 | 实际每次运行的最终配置与种子 |
| 逐次结果 | 预测保存、指标和统计汇总 | 六数据集真实运行输出 |
| 数据来源与过滤 | 已实现的规则和记录入口 | 实际来源、版本、标签语义与文件哈希 |
| 端点覆盖 | 自动检查及严格上下文分离模式 | 对实际公开划分执行检查并保存报告 |

## Figure 6

```bash
sbed audit --split-dir data/processed/review/split_00 --out-dir results/review_audit --dataset Review --samples 50 100 200 400 800 --repeats 20 --k-cross 16 --k-same 16
sbed plot-audit --inputs results/review_audit --out-dir results/review_audit_figures
```

Senate和House1to10使用各自真实划分再运行。该脚本从森林原始估计计算所有非对角项误差，并输出解析MSE对照，不会填入原稿的0.081等数值。运行结果若与原图不同，应核对后用真实输出更新论文。

## 何时更新论文声明

代码和真实实验材料均上传并验证后，在Data Availability填写实际SBED仓库、真实release/commit、已公开材料范围，并引用SigFJProp来源。只上传这个参考代码包时，应如实称为参考实现；不能写成原稿所有实验材料均已公开。

默认森林采样器为便于核查的顺序Python版本，并不代表论文所宣称的并行效率。大图预处理可能耗时且占用较多内存；先在小图验证，再按实际硬件测量完整运行成本。GPU执行未在本次核验中测试。
