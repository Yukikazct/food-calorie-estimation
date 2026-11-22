# DFood-TJ 外部中餐标注核验

2026-11-18。从 [DFood-TJ V3 的 DataCite 记录](https://api.datacite.org/dois/10.57760/sciencedb.28012)进入 [SciDB 官方页](https://www.scidb.cn/en/detail?dataSetId=d2f2d7cccecb49739b7428066741fb39)。官方将该数据标为 CC0。此处只处理 `DFoodTJ-Seg.zip`，不把 `DFoodTJ-F-Nutr.zip` 的称重记录与分割图按编号合并。

## 到手的证据

- 官方 `DFoodTJ-Seg.zip` 文件 ID `dbb36b5994108ea22ba3be3050463c96`，大小 **2,712,730,800 字节**，目录公布 MD5 `9be5ff1324e0e1db6d320a22cd75e469`。下载只用了官方入口的 HTTP Range、核验 `206` 与 `Content-Range`，**没有验完整 ZIP 的 MD5**。
- 读取真实 ZIP 中央目录，`DFoodTJ-Seg/img/` 有 **3,932 张图**，`DFoodTJ-Seg/maskrcnn_groundtruth/` 有 **3,932 张掩码**，均可按同一文件名主体一对一配对；没有未配对项。第一批固定哈希抽样的 **12 对**按 ZIP CRC 读取后均能解码、尺寸一致，掩码都是 8 位灰度。这是部分样本校验，不能写成已核验 3,932 对的图像内容。
- 只读检查包内官方 `generating_program/groundtruth_export.py`（未执行）：背景为 0，每张图的多边形顺次写入非零实例序号，后写的轮廓可覆盖先写的像素；导出的掩码不保存菜名。不能把灰度 1、2 等解释为米饭、豆腐。这里只能直接评估或监督逐菜轮廓／定位；具体菜名和营养需要另一份可核验的实例级标签。
- 这是**不同发布的数据集**，不是已经确认来自互不重叠的食堂或拍摄者。原论文的[数据来源说明](https://www.nature.com/articles/s41597-026-07334-9)表明含公开食物照片；与 DishSeg24K 之间仍要保留跨库去重及来源分组检查。

## 外部样本实测

读取种子哈希顺序中紧接首批探查的 **48 对**，全部通过 ZIP CRC、解码、尺寸和灰度格式检查。用原图 SHA-256、64 位 dHash 距离 ≤5 检查与已用 DishSeg24K 图片及样本内部的重复候选，没有发现需剔除的重复或空标注。审计样本只用于推理和评分，保留原阈值，不训练、不校准。36 张是单实例，12 张是多实例（共 41 个真值）。本节评估从灰度实例标签得到的外接框及可见轮廓，不评价具体菜名或克数。

| 冻结方法 | 单实例定位精确率 / 召回 | 多实例定位精确率 / 召回 | 多实例匹配数 |
|---|---:|---:|---:|
| 旧 YOLO | 10.81% / 11.11% | 68.18% / 36.59% | 15/41 |
| 新轮廓模型的框 | 7.69% / 11.11% | 75.00% / 51.22% | 21/41 |
| Grounding DINO Tiny | 69.23% / 100.00% | 75.86% / 53.66% | 22/41 |
| 网页现用 Qwen3-VL | 79.55% / 97.22% | **87.10% / 65.85%** | **27/41** |

多实例图上，新轮廓模型按真值掩码的 IoU ≥0.50 匹配了 17/41 个轮廓；网页当前模型不输出掩码，不能拿框当作像素级准确率比较。合并两个子组，网页当前模型按框匹配 62/77，精确率 82.67%、召回 80.52%；新轮廓模型 25/77、精确率 31.25%、召回 32.47%。这一小批外部样本支持保留网页模型，不足以宣布对所有真实食堂的准确率。

下一轮如用 DFood-TJ 扩充训练，先保留这 48 张为复查对照，另按可核验的原始来源冻结训练、开发和新测试；优先补多实例、小份与重叠实例。灰度掩码没有菜名，识别训练仍需要人工核对的逐菜命名；不要用本轮预测回填为真值。

## 本机复现

分段字节与 `Content-Range` 在 `data/raw/dfood_tj_v3/seg_range_probe_v1/`，中央目录与抽样 SHA-256 在 `data/processed/dfood_tj_seg_probe_v1/`。若另行取得官方完整 ZIP，可用下面的离线命令核验原始体积、MD5、成员命名和同尺寸抽样，不自动解压或混入训练。

第二批部分归档核验在 `data/processed/dfood_tj_seg_external_audit_v1/`，复测清单在 `data/processed/dfood_tj_seg_localization_v1/`、固定协议及逐图结果在 `runs/dfood_tj_external_localization_v1/`。从已核验的全部字节范围重新推理不需要下载完整 ZIP。

```bash
.venv-sitting-posture/bin/python scripts/audit_dfood_tj_seg.py --output data/processed/dfood_tj_v3/seg_full_audit.json
.venv-sitting-posture/bin/python scripts/audit_external_dfood_localization.py --sample data/processed/dfood_tj_seg_external_audit_v1/sample.json --raw data/raw/dfood_tj_v3/seg_range_probe_v1 --data-output data/processed/dfood_tj_external_recheck --output runs/dfood_tj_external_recheck
```
