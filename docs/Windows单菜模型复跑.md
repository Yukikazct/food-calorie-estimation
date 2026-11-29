# Windows 单菜模型复跑

2026 年 11 月 29 日，在 Windows 的项目虚拟环境用 Python 3.12.10、PyTorch 2.8.0 CPU 和 torchvision 0.23.0 CPU 跑通官方数据准备、真实训练、评估和网页推理。训练采用课程 B 组设定，MobileNetV3-Small 微调最后一个特征块，种子 42，训练 12 轮，按验证 Macro-F1 选第 9 轮。[训练配置](../configs/clean_v2.json) · [运行记录](../runs/food10_windows_recovery_20261129/summary.json)

| 划分 | 照片数 | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| 训练 | 5,994 | | |
| 验证 | 1,500 | 87.40% | 0.8740 |
| 官方测试 | 2,500 | **91.48%** | **0.9147** |

官方归档完整校验后抽取课程十类，沿用已审查重复图和官方测试划分。测试在选定权重后执行一次。这次为 Windows 的独立复跑，历史三次重复与课程论文继续使用各自记录。[官方测试明细](../runs/food10_windows_recovery_20261129_test/metrics.json) · [混淆矩阵](../runs/food10_windows_recovery_20261129_test/confusion_matrix.csv) · [训练曲线](../runs/food10_windows_recovery_20261129/training_curves.png)

## 使用本次训练权重

在 README 所说明的同名 Windows 环境中，从项目根目录执行。权重 SHA-256 为 `d0926cb57b28a39c859d17ec1103823dcc726eb53d9f6fb188964eeba82b8422`。

```powershell
$foodAppPython = '.\.venv-sitting-posture\Scripts\python.exe'
& $foodAppPython -X utf8 scripts/start_food_app.py --device cpu --port 0 --open-browser --checkpoint runs/food10_windows_recovery_20261129/checkpoint.pt
```

用上述启动入口和实际权重验证了本机首页、模型就绪、官方测试图上传和热量接口。照片 `pizza/1001116` 返回披萨、华夫饼、肉酱意大利面三个候选。确认披萨并输入 150 克后，返回引用四条 USDA 记录的 **351.0–430.5 千卡**。[本机接口记录](../runs/food10_windows_recovery_20261129/windows_api_smoke.json) · [训练权重](../runs/food10_windows_recovery_20261129/checkpoint.pt)

## 从官方数据复跑

归档约 5 GB。首次运行会下载并核对归档及 ImageNet 初始化权重，再抽取课程选用的类别。训练和测试目录已存在时换一个新目录，并保持训练权重路径一致。

```powershell
$foodAppPython = '.\.venv-sitting-posture\Scripts\python.exe'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $foodAppPython -X utf8 scripts/download_pretrained.py
& $foodAppPython -X utf8 scripts/download_food101.py --prepare --config configs/clean_v2.json
& $foodAppPython -X utf8 -m foodcal train --mode last_block --device cpu --config configs/clean_v2.json --output runs/food10_windows_reproduce
& $foodAppPython -X utf8 -m foodcal evaluate --split test --device cpu --manifest data/processed/food101_10_clean_v2/manifest.csv --checkpoint runs/food10_windows_reproduce/checkpoint.pt --output runs/food10_windows_reproduce_test
```
