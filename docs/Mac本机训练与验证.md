# Mac 本机训练与验证

2026 年 12 月 13 日，从 `main` 的 `e5c551c` 更新。在 Apple M5 Pro、macOS 26.5.1 上使用已有的 `.venv-sitting-posture/`。Python 3.12.2、PyTorch 2.8.0、torchvision 0.23.0，MPS 可用。未变更依赖。日常演示只需[启动网页](../README.md)和[两组照片](../现场演示/README.md)，无需再次训练。

## 网页实际使用的模型

- 单菜使用 DINOv2-Base 和 180 类线性分类头。训练固定骨干，只更新分类头。煎饺、肉酱意大利面在两个数据集中共享类别。
- 混盘由 Grounding DINO Tiny 定位餐盘。DINOv2-Base 提取椭圆裁剪特征，三组区域识别头和集合预测头生成菜名。DINOv2-Small 用全图检索最多九位不同参与者的同菜实称份量，取中位数作为参考克数。热量按勾选项和 [DFood-TJ 菜谱](https://doi.org/10.57760/sciencedb.28012)换算。
- Food-101 十类单独训练了一份备用模型。默认网页中的「课程十类」选项依然使用 180 类模型，只限制候选范围。

## 数据核对

[飞桨作者项目](https://aistudio.baidu.com/projectdetail/3395323)公开的 [VIREO Food-172 数据包](https://aistudio.baidu.com/datasetdetail/124758)已下载到 `data/raw/vireofood172/splitedDataset.zip`，大小 1,195,415,207 字节，SHA-256 为 `10a71456d796254ccc0f9baae277eff5e1e639d6bac4f2ff020a892bd9c5cff9`。压缩包通过 CRC 检查。解压后 110,241 张图片均能按类别号和文件名对应[研究划分](https://github.com/Daniel23589/LLM-MTFR/tree/c56a8b32e11ec47b515c8e68dae3001158ce91b7/food_datasets/VireoFood-172/annotations)。

训练严格沿用已去重的[训练、验证清单](../notebooks/data/unified_train_val.csv.gz)和[留出清单](../reports/course_submission/evaluation_manifests/unified_test.csv)。归档中的 `train/eval` 仅用于定位文件。清单包含的 106,401 张 VIREO 图片逐张通过 SHA-256 核对。[下载核验记录](../reports/mac_20261213/vireo_download_audit.json)

| 180 类联合训练数据 | 训练 | 验证 | 留出测试 |
| --- | ---: | ---: | ---: |
| VIREO Food-172 | 62,897 | 10,742 | 32,762 |
| Food-101 十类 | 5,989 | 1,500 | 2,499 |

Food-101 验证集仅从官方训练集派生。联合模型对两来源一起查重，又排除了 Food-101 内部重复组中的 5 张训练图和 1 张测试图，故与十类独立训练的 5,994 / 1,500 / 2,500 张略有差异。[数据审查与发布实验](VIREO中餐172类识别实验.md)

## 实验记录

### 180 类单菜

按课程训练方案，固定种子 1209180，Food-101 样本的损失权重分别为 1、2，各训练 60 轮。取两来源验证集首选正确率的等权均值选模，平分时优先较早轮次，再优先较小权重。锁定分类头以后才计算留出指标。

[第一轮尝试](../reports/mac_20261213/fp16_pilot_selection.json)把整个骨干转为半精度，两来源验证均值仅 74.58%。发现问题时已开始编码留出图片，随即停止，未计算该轮的留出分数，未部署该权重。用 120 张 VIREO 验证照片核对，直接半精度提取的特征与全精度平均余弦相似度仅 0.234，自动混合精度达到 0.999997。正式复训保留全精度权重，在 MPS 上启用自动混合精度，固定原有数据划分、随机种子和优化参数。每组首批特征另与全精度核对。

本机在两组共 120 个候选中选中 Food-101 权重为 2 的第 58 轮，验证集首选正确率均值为 **93.00%**。网页已加载这次复训的分类头。仓库保留原发布版，两版的测试数据划分相同。

| 来源 | 验证首选正确率 | 留出首选正确数 | 留出首选正确率 | 留出前三命中率 |
| --- | ---: | ---: | ---: | ---: |
| VIREO Food-172 | 89.94% | 29,400 / 32,762 | 89.74% | 97.05% |
| Food-101 十类 | 96.07% | 2,452 / 2,499 | 98.12% | 99.64% |

[训练配置](../reports/mac_20261213/unified_protocol.json) · [验证选模](../reports/mac_20261213/unified_selection.json) · [留出结果](../reports/mac_20261213/unified_test_metrics.json)

[逐图核对](../reports/mac_20261213/ranking_audit.json)沿用锁定权重和已提取的测试特征。两版在 VIREO 上有 11 张首选不同，复训版多命中 3 张。Food-101 首选全部一致。按各来源有真实标签的类别计算，复训版 Macro-F1 分别为 0.8989 和 0.9865。[验证曲线数据](../reports/mac_20261213/unified_validation.json)

[本机测速](../reports/mac_20261213/benchmark.json)使用 20 张验证图，单张输入，预热后各测 100 次。从已载入的图像张量到分类分数平均 8.22 毫秒，从本地文件到前三候选平均 10.28 毫秒。两者均不含模型初始化、网页传输和混盘处理。

[课程十图网页复测](../reports/mac_20261213/ten_photo_web_results.json)按原评测预先指定模式，单菜采用首选类别对应的标准份量，混盘计入全部候选。平均绝对误差为 116.57 千卡/图，参考能量落在区间内的有单菜 3/5、混盘 2/5。现场演示另按讲解效果选图和输入克数，不能用这组演示结果推断准确率。

### 中餐混盘

在 55 位参与者、418 餐、1,605 份实称菜上训练，种子 26112615、26112616、26112617。区域头各训练 36 轮，集合头各训练 56 轮。固定[原方案](中餐三种子识别融合与估重复核.md)的 0.45 阈值。两组均通过预定的热量误差降低、含错漏克差不升、漏报不增的检查。未对 100 餐最终留出集重新评分。

| 组别 | 餐数 | 原 Small 热量 MAE | 本机复训热量 MAE | 本机漏报 / 多报份数 |
| --- | ---: | ---: | ---: | ---: |
| 开发 | 89 | 183.71 | 176.45 | 108 / 30 |
| 校准 | 69 | 215.71 | 179.57 | 84 / 23 |

热量 MAE 的单位为千卡/餐，按全部候选合计与实称换算值之差的绝对值取平均。现场用户还可以排除误报。模型会漏菜，不能把自动合计当作整餐实测值。[训练配置](../reports/mac_20261213/mixed_protocol.json) · [本机混盘指标](../reports/mac_20261213/mixed_metrics.json) · [权重校验](../reports/mac_20261213/mixed_selection.json)

### 十类单菜备用

固定 DINOv2-Base，使用 CLS 与平均局部特征，训练线性头 25 轮。种子 42，按准确率和 Macro-F1 两项验证指标与同划分的 MobileNetV3-Small 对照。验证准确率 98.07%，Macro-F1 为 0.98065。锁定权重后，官方测试首选 2,479 / 2,500（99.16%），前三命中 2,498 / 2,500（99.92%）。[选模记录](../reports/mac_20261213/food10_selection.json) · [测试记录](../reports/mac_20261213/food10_test_metrics.json)

### 在这台 Mac 上复跑

从项目根目录执行，每次指定一个尚不存在的输出目录。以下命令复用本机已有原图、预训练骨干、数据清单、冻结餐盘框、参考库及旧模型的对照记录。仅克隆 Git 仓库无法还原这些本地资产。

```bash
.venv-sitting-posture/bin/python scripts/train_local_unified.py --device mps --output runs/unified_mac_replay
.venv-sitting-posture/bin/python scripts/train_local_mixed_plate.py --device mps --output runs/dfood_mac_replay
.venv-sitting-posture/bin/python scripts/study_food10_dino_probe.py --device mps --incumbent runs/food10_clean_v2/seed42/B_last_block --output runs/food10_dino_replay
```

本机单菜部署保留 `models/unified-dishes-local/` 下的 `head.safetensors`、`class_ids.json`、`protocol.json`、`validation.json` 和 `selection.json`。原始运行目录为 `runs/unified_mac_amp_20261213/`。

本机混盘部署保留 `runs/dfood_local_base_v1/`、`runs/dfood_energy_public_676/` 以及 `data/processed/dfood_energy_public_676/menu.json`。重新训练还需保留 `runs/dfood_plate_features_public_676/` 和 `runs/dfood_public_plate_crop_v1/`。另存的复跑目录不会覆盖网页部署。

如单独演示本机十类备用权重，用以下命令另开一个端口，再选「课程十类 · Food-101」。

```bash
.venv-sitting-posture/bin/python scripts/start_food_app.py --device mps --port 0 --open-browser --checkpoint runs/food10_dino_mac_20261213/web.pt
```
