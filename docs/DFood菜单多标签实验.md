# DFood 94 菜多标签分类实验

## 目的

网页中餐单盘模型的 presence 头只给出候选，development top-3 召回为 0.6679、held-out 为 0.6217（precision@3 0.6118）。本实验检验：用 DFood-TJ 真实托盘图端到端训练一个 94 菜多标签分类器，能否提高菜单内候选召回，并直接替代现有 presence 头。

## 数据与隔离

- 图像与菜单：`data/processed/chinese_portions_v2/{photos.json,menu.json}`。
- 固定划分：`runs/chinese_portion_study_v1/menu/splits.json`，按匿名参与者分组，train 1495 / development 482 / calibration 336 / held-out 334。
- 标签来自每张照片的具名重量记录：train 4011 个标签、90 个有正例类；development 1060；held-out 986。
- 菜单 94 类，ID 不连续（缺 13、14、70、74 等），代码统一用 `dfood_%03d` 字符串。
- development 只用于选轮次；held-out 在训练和选模冻结后只评一次。

## 方法

- MobileNetV3-Small，输入 letterbox 到 256×256，缓存为 `runs/dfood_multilabel_v1/cache_256_uint8.npy`（2311×256×256×3）。
- ImageNet 初始化；只把 `classifier.3` 改为 94 维。加载时必须先过滤 `classifier.3.*`，否则会报 `RuntimeError: Error(s) in loading state_dict for MobileNetV3: size mismatch for classifier.3.weight ... [1000,1024] vs [94,1024]`。
- BCEWithLogitsLoss；`pos_weight=sqrt((N-pos)/pos).clip(1,12)`。
- AdamW，lr 3e-4，weight decay 1e-4，cosine，batch 32，最多 30 epoch，patience 8。
- 增强仅随机水平翻转与亮度 0.9–1.1。
- 以 development top-3 召回选模。

## 结果

训练 30 epoch，104.7 秒。development 最佳为 epoch 24：top-3 召回 0.65283、precision@3 0.47856，top-5 召回 0.74717。

held-out 只评一次：

| 指标 | 数值 |
|---|---:|
| top-1 召回 | 0.27890 |
| top-3 召回 | 0.61359 |
| top-3 precision | 0.60379 |
| top-5 召回 | 0.72211 |
| top-5 precision | 0.42635 |
| 至少命中一个目标的图片 | 93.41% |
| 全部目标都命中的图片 | 31.74% |

现有 presence 头基线：development top-3 召回 0.6679，held-out 0.6217 / precision@3 0.6118。新模型 held-out top-3 召回低 0.8 个百分点，precision 也略低，没有超过基线。

## 结论

保留负结果，不导出模型、不接网页、不改默认部署。说明仅换更直接的端到端多标签目标、使用真实托盘图，并不自动超过原 presence 头；瓶颈可能在 94 类长尾、单图多标签的阈值/排序，以及训练图与网页实际拍摄域的差异。若继续，应先做按类别的误差分析并补充真实食堂域图片，而不是直接加大模型。

## 产物

- 训练脚本：`scripts/train_dfood_multilabel.py`
- 运行目录：`runs/dfood_multilabel_v1/`，含 `checkpoint.pt`、`history.csv`、`heldout_metrics.json`、`heldout_predictions.csv`、`train.log`
