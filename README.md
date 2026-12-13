# 菜品识别与热量区间估算

《神经网络与深度学习》课程第 02 题。**单菜**从 180 类菜品中给出前三个候选，用户确认菜名并输入食用克数。**中餐混盘**列出多道菜和参考份量，按勾选的菜品合计热量。

## 启动方法

**已配置好的 Mac** 可离线运行。双击 [start_food_app.command](start_food_app.command)，浏览器会打开 [本机网页](http://127.0.0.1:8780/)。演示期间保持终端窗口开启。也可在项目根目录运行

```bash
.venv-sitting-posture/bin/python -m foodcal check
.venv-sitting-posture/bin/python scripts/start_food_app.py --open-browser
```

本机使用 Python 3.12.2、PyTorch 2.8.0、torchvision 0.23.0 和 Apple MPS。若端口被其他服务占用，在启动命令末尾加 `--port 0`。

**首次克隆** 请先按 [Mac / Windows 环境说明](docs/课程实验与复现.md) 安装依赖，再按 [模型说明](models/README.md) 准备权重。仓库附带发布版单菜分类头，单菜识别还需 DINOv2-Base。混盘另需定位模型、识别权重和称重参考库。已有模型即可推理，无需下载训练集。

## 现场演示

[单菜品 5 张](现场演示/单菜品/) · [多菜品 5 张](现场演示/多菜品/) · [一页速查 PDF](现场演示/现场速查.pdf) · [逐图操作和来源](现场演示/README.md)

| 网页入口 | 第一张图怎么演示 | 本机估计热量（千卡） |
| --- | --- | --- |
| 菜品识别 | 上传[披萨](现场演示/单菜品/01.png)，点选「披萨」，保留类别参考，填 **104 克**，点「确认并计算热量」 | **270.9**，范围 243.4–298.5 |
| 中餐混盘估重 | 上传[四菜餐盘](现场演示/多菜品/01.png)，勾选杂粮饭、青菜、葱油冬瓜和香菇蒸鸡，估计共 **513 克** | **449.20**，范围 374.23–697.97 |

**热量（千卡）＝可食重量（克）× 每 100 克能量 ÷ 100**。营养值取自 [USDA、香港食物安全中心及 DFood-TJ 等资料](docs/营养数据来源.md)。单菜范围反映不同配方的差异，混盘范围反映同菜实称份量的差异。单张照片无法确定实际食用量或精确热量。

## 神经网络与训练方法

- **单菜分类**　冻结预训练视觉 Transformer **DINOv2-Base**，提取 768 维图像特征，只训练 180 类线性分类头。用 AdamW 和加权交叉熵训练，分别为 Food-101 样本设置 1 倍和 2 倍权重，各跑 60 轮。按两个验证集首选正确率的平均值选模，本机选中 2 倍权重的第 58 轮。
- **混盘识别与估重**　**Grounding DINO Tiny** 定位餐盘，冻结的 **DINOv2-Base** 提取盘面特征。区域识别头学习每道菜是否出现，集合预测头用匈牙利算法匹配菜名，两者分别训练 36 和 56 轮。用三个随机种子重复训练，取平均分。**DINOv2-Small** 检索相似餐照，取最多 9 位不同参与者同一道菜实称克数的中位数作为参考。
- **课程对照实验**　用 ImageNet 预训练的 **MobileNetV3-Small** 做十类分类。先比较冻结骨干与解冻最后一个特征块，再保持末块解冻，比较有无颜色增强。[三组对照结果](docs/课程实验与复现.md)

## 数据集来源与构成

| 数据来源 | 本项目使用的样本 | 数据划分 |
| --- | --- | --- |
| [VIREO Food-172 图像包](https://aistudio.baidu.com/datasetdetail/124758) · [研究划分](https://github.com/Daniel23589/LLM-MTFR/tree/c56a8b32e11ec47b515c8e68dae3001158ce91b7/food_datasets/VireoFood-172/annotations) | 172 类中餐，原包 110,241 张，去重后用 106,401 张 | 训练 62,897，验证 10,742，测试 32,762 |
| [ETH Zürich Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) | 选披萨、汉堡、薯条、热狗、炒饭、煎饺、寿司、冰淇淋、华夫饼和肉酱意大利面，共 9,988 张 | 训练 5,989，验证 1,500，测试 2,499 |
| [DFood-TJ V3](https://doi.org/10.57760/sciencedb.28012) | 选取 676 餐，包含照片、菜名、逐菜称重及菜谱。训练组共 55 人、1,605 份菜，覆盖 87 种菜品 | 按参与者分组，训练 418 餐，开发 89 餐，校准 69 餐，留出 100 餐 |

单菜合并了两个数据集共有的煎饺和肉酱意大利面，共 **172 + 10 − 2 = 180 类**。Food-101 保留官方训练和测试边界，验证集仅从官方训练集划出。对两个数据集统一查重后，按[固定清单](notebooks/data/unified_train_val.csv.gz)训练，锁定模型后才评估[留出集](reports/course_submission/evaluation_manifests/unified_test.csv)。

**Mac 复训结果**　单菜在 VIREO 和 Food-101 留出集的首选正确率分别为 **89.74%** 和 **98.12%**。混盘在 69 餐校准组的整餐热量平均绝对误差为 **179.57 千卡/餐**。本轮未对 100 餐混盘留出集重新评分。

[本机复训与验证](docs/Mac本机训练与验证.md) · [训练 Notebook](notebooks/train_unified_dishes.ipynb) · [课程评估报告](reports/course_submission/README.md) · [答辩 PPT](reports/course_submission/校园食堂菜品识别与热量估算答辩.pptx) · [论文 PDF](paper/main.pdf)
