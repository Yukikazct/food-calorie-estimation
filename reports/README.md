# Food-101 十类实验报告

课程结果采用 [clean v2](food10_clean_v2/summary.json)。清单排除 6 张经审查的同源训练图，包含训练 5,994 张、验证 1,500 张、官方测试 2,500 张。用验证 Macro-F1 选出的种子 42 末块微调模型在官方测试中正确识别 2,284 张，Accuracy 为 91.36%，Macro-F1 为 0.913296。[划分复核](food10_clean_v2/split_review_verification.json) · [选模记录](food10_clean_v2/seed42_selection.json) · [测试指标](food10_clean_v2/deployed_test_metrics.json)

- 三种训练条件各重复三个种子，发布 9 组[结果表](food10_clean_v2/results.csv)、[统计汇总](food10_clean_v2/summary.json)、[对照图](food10_clean_v2/figures/controls.png)、[训练曲线](food10_clean_v2/figures/seed42_curves.png)和[混淆矩阵](food10_clean_v2/figures/deployed_confusion.png)。
- [独立核验](food10_clean_v2/verification.json)覆盖 18 份原始预测、36,000 行结果及 9,994 张源图。[冻结实验计划](food10_clean_v2/fixed_plan.json)和[同源审查清单](../configs/food101_reviewed_pairs.csv)记录划分与选模依据。
- [复杂度和推理耗时](food10_clean_v2/deployment_benchmark.json)来自 20 张验证图上的批量大小 1 测试。记录包含 Conv2d 和 Linear 的 MAC、五轮预热后的纯前向耗时，以及从读取预热文件到输出 Top-3 的耗时。
- [案例索引](food10_clean_v2/example_selection.json)保留官方测试样本 ID、标签、预测、分数和源图哈希。案例拼图按索引生成在本机 `runs/food10_clean_v2/figures/examples.png`。

训练与数据准备见[项目 README](../README.md)，完整分析见[实验结果](../docs/实验结果.md)，英文 IEEE 论文见 [PDF](../paper/main.pdf)。使用 [clean v2 配置](../configs/clean_v2.json)和种子 42、43、44。复跑时只改变 `training.seed`，用新输出目录及 `--no-deploy` 保留当前权重。原始逐图预测、训练历史、模型与数据在本机的 `runs/`、`models/` 和 `data/` 下。

在项目根目录运行以下命令可复核已有运行并重新导出发布证据。基准源文件的命名对应本次导出的记录。

```sh
.venv-sitting-posture/bin/python scripts/verify_food_results.py \
  --config configs/clean_v2.json \
  --runs-template 'runs/food10_clean_v2/seed{seed}' \
  --plan runs/food10_clean_v2/fixed_plan.json \
  --output runs/food10_clean_v2/verification_recheck.json
.venv-sitting-posture/bin/python scripts/export_food10_clean_v2.py
```

如需另外测量推理耗时，指定清单、权重和新的输出文件。耗时随本机负载而变化。

```sh
.venv-sitting-posture/bin/python scripts/benchmark_food_classifier.py \
  --checkpoint models/food10/best.pt \
  --manifest data/processed/food101_10_clean_v2/manifest.csv \
  --device mps --output runs/food10_clean_v2/deployment_benchmark_recheck.json
```

[最初划分](food10/)与[第一轮清理](food10_clean_v1/)的结果保留作历史记录。

## DFood-TJ 中餐混盘

2026 年 11 月 30 日的结果覆盖 26 餐补充复核、原 100 餐的照片扰动、裁盘便携包迁移及轻量定位对照、训练折的分数融合，以及开发和校准组的一次提问模拟和误差来源诊断。[指标汇总](dfood_public_20261130/metrics.json) · [照片扰动配对图](dfood_public_20261130/image_stress_pairs.png)
