# MFP3D 单图点云重量对照

MFP3D 将单张 RGB 的图像特征与重建点云特征融合。原论文主结果报告体积和能量，其代码与数据发布还支持 `weight` 克数。本实验按相同的重量目标独立实现轻量对照，采用已在本机固定的 DINOv2-S 与自行实现的点集回归和迟融合。它使用上游公开的 `depth` H5，原始数据来自逐件记录实称克数的 MetaFood3D。[MFP3D 论文](https://arxiv.org/html/2411.10492) · [上游项目](https://github.com/jingema99/MFP3D/tree/b6df6214f6f90c246084cff5fe452371b7fd22fd) · [MetaFood3D 采集与称重](https://arxiv.org/html/2409.01966) · [数据许可](https://lorenz.ecn.purdue.edu/~food3d/)

## 数据和方法

当前发布的 `depth/train.h5` 有 517 行，`depth/test.h5` 有 107 行，与论文描述的旧版对象数不同。仅用路径元数据检查独立性时发现 `Crab/new_crab_1` 同时出现在两份文件，点云和 RGB 路径一致。从训练删除第 218 行并保留官方测试的第 38 行，下标从零开始。冻结内部划分以点云路径中的实物代号为组，其中同代号的两条 `Almond_3` 归在同组。剩余 413 行、412 组用于拟合，103 行、103 组用于验证。正式比较前还检查两组的预处理 RGB 和点云文件内容摘要无完全重叠。[冻结划分](../runs/mfp3d_source_check_20261125/split_protocol.json) · [样本身份和摘要](../runs/mfp3d_depth_weight_20261125/sample_ids.json) · [发布的数据目录](https://drive.google.com/drive/folders/1LLnCdxC_piPKTw2H0LsCxNu3hHkHfB6u)

RGB 分支用 H5 中已经准备的 224×224 原输入，加 ImageNet 归一化后提取 DINOv2-S 的 CLS 向量。点云分支使用同一张 RGB 预测得到的 1,024 个相对坐标。它的统计特征包含分位数、跨度、相关性及协方差特征值，小型点集编码器同时学习逐点特征并作最大和平均池化。迟融合在输出之前合并两路表示。一直使用同一批样本和回归目标。输入没有实际深度、餐盘物理尺寸或整盘净重，云坐标跨度和体积代理只描述相对几何。[实施与锁定设置](../runs/mfp3d_depth_weight_20261125/protocol.json)

对每种输入比较两类方法。核岭回归使用 RGB 余弦核、相对几何核或二者等权核，并从预先固定的目标和正则化候选中按验证 MAE 选择。可训练头采用标准化对数克数、AdamW 和 Huber 损失，按同一个验证指标早停和选轮次。总体中位数只用拟合集。有真实类别的中位数使用至少三个拟合实物组估计，数据不足时回退至总体中位数。后者是已知类别的基线，学习模型不读取类别。各方法选择后均保留权重、来源和预测。[候选配置与成绩](../runs/mfp3d_depth_weight_20261125/validation_metrics.json) · [锁定选择](../runs/mfp3d_depth_weight_20261125/selection.json)

## 开发集结果

| 方法 | 选定实现 | 103 个配对验证样本 MAE（克） | RMSE（克） |
| --- | --- | ---: | ---: |
| 总体中位数 | 拟合集常数 | 91.92 | 149.11 |
| 真类别中位数 | 至少三个同类拟合实物组 | 69.58 | 124.18 |
| RGB | 冻结 DINOv2-S 与回归头 | 42.72 | 83.55 |
| 相对点云 | 统计几何与核岭 | 73.90 | 128.53 |
| RGB + 相对点云 | 点集编码与两路迟融合 | 45.76 | 82.53 |

两类模型的对照都显示，在这批样本上 RGB 更适合降低 MAE。融合的 MAE 比 RGB 多 3.04 克，RMSE 少 1.02 克，说明两个指标对大误差的权重不同。根据预先固定的 MAE，主模型锁定为 RGB。独立复算逐条匹配原训练 H5 中的验证克数，并重新计算 MAE 和 RMSE，结果一致。[独立复算](../runs/mfp3d_depth_weight_20261125/development_independent_verification.json) · [验证逐份预测](../runs/mfp3d_depth_weight_20261125/validation_predictions.csv)

## 官方测试结果

在选择记录落盘后，下载了 65,781,077 字节的官方 `depth/test.h5` 并核对文件大小、HDF5 签名及 SHA-256。保留原来的全部 107 个分组，确认其保守实物代号、准备后的 RGB 张量和点云与开发组无完全重叠。脚本先生成五组固定预测，再读取一次重量标签并统一评分。CSV 的 MAE、RMSE、WAPE 和配对差值由独立脚本复算一致。[下载核验](../runs/mfp3d_depth_weight_20261125/official_test_download.json) · [测试开封记录](../runs/mfp3d_depth_weight_20261125/official_test_opened.json) · [独立复算](../runs/mfp3d_depth_weight_20261125/official_test_independent_verification.json)

| 方法 | 测试 MAE（克） | RMSE（克） | 绝对误差 P90（克） | WAPE |
| --- | ---: | ---: | ---: | ---: |
| 总体中位数 | 107.49 | 184.92 | 236.00 | 73.40% |
| 真类别中位数 | 85.93 | 162.65 | 236.00 | 58.68% |
| RGB（开发集选定） | 65.81 | 124.36 | 185.70 | 44.94% |
| 相对点云 | 80.55 | 156.16 | 154.64 | 55.01% |
| RGB + 相对点云 | 58.57 | 112.04 | 171.22 | 40.00% |

在同一批实物上，融合的绝对误差平均比 RGB 少 7.24 克，约 11%。按实物配对重采样的 95% 百分位区间为 −14.08 至 −0.95 克。融合模型加入点云分支且参数更多，此对照衡量整个模型的增益。开发集和测试集的名次相反，所以保留按开发集选定的 RGB 主模型。测试仅覆盖 MetaFood3D 已准备好的单份食物，尚无常见中餐混盘或随手拍的单图估重结论。原论文报告的体积 MAE 使用毫升，不能与克数相换。网页仍沿用现有份量确认流程。[测试指标](../runs/mfp3d_depth_weight_20261125/official_test_metrics.json) · [逐样本预测](../runs/mfp3d_depth_weight_20261125/official_test_predictions.csv) · [官方样本标识](../runs/mfp3d_depth_weight_20261125/official_test_sample_ids.json)

## 本机复现

脚本继续使用项目指定环境。此轮从 PyPI 核验 `h5py 3.15.1` 的 Python 3.12 macOS arm64 wheel 后解压到临时目录，通过 `--h5py-package` 加载。临时目录的 `wheel.sha256` 含该 wheel 摘要 `b51469890e58e85d5242e43aab29f5e9c7e526b951caab354f3ded4ac88e7b76`，项目依赖没有改动。具备已核验训练文件及冻结划分后，开发跑使用新的输出目录，只需下列命令。官方测试已有锁定产物，可用保存的预测核对指标。[固定 wheel](https://pypi.org/project/h5py/3.15.1/#files)

```bash
.venv-sitting-posture/bin/python scripts/study_mfp3d_weight.py develop \
  --h5py-package /path/to/verified-temporary-wheel-directory \
  --output runs/mfp3d_weight_development_recheck --device mps
```
