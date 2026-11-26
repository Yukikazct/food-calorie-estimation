# ACETADA 格卡与水果沙拉估重

在 50 名新参与者的正式留出复核中，有 27 人的餐前菜单列有水果沙拉。将自动框内可见有色像素除以格卡投影面积，平均绝对误差为 **43.20 g**，同框原始面积为 **39.64 g**，仅用开发组同菜中位数为 **35.04 g**。开发阶段观察到的格卡收益未在这批人上复现。目标菜名在开发阶段依据出现频数选定，并在查看留出照片之前冻结。每名参与者只用一张餐前彩照，克数取自对应菜品的餐前分项称重。[数据协议](../runs/new_rgb_portion_projects_audit_v1/acetada_before_meals_v1/protocol.json) · [正式留出成绩](../runs/acetada_reserved_fruit_v1/result.json)

## 格卡的来源与尺度

Purdue 的 ACETADA 发布资料和论文说明，mFR24 在餐前、餐后采集照片，画面内的格卡用于尺度校准。澳大利亚 ACE 喂养试验要求参与者把已知形状、颜色和尺寸的彩色方格物体放入画面，应用会提示缺卡，并辅助手机与水平面成 45°–60°。这些实验室供餐的手持图与随手拍摄的普通餐照有不同的拍摄条件。[数据发布](https://skynet.ecn.purdue.edu/~coburn6/ACETADA/) · [数据 DOI](https://doi.org/10.21227/t6g9-3g89) · [ACETADA 论文](https://arxiv.org/abs/2507.07048) · [ACE 试验报告](https://doi.org/10.1016/j.ajcnut.2024.04.030) · [试验方案](https://doi.org/10.2196/32891)

2016 年的 mFR 系统论文建议将标记置于食物左下方，当时把信用卡大小列为未来改款。2017 年的另一篇论文描述了信用卡大小的 5×4 色格，也指出离格卡较远的物体在透视校正后误差会变大。上述材料未给出本发行版所用卡片的实物编号、印刷黑框长宽或单格毫米数。本实验保留格卡面积为单位。面积换算仅针对二维投影，餐碗高度和堆叠食物都会偏离假定桌面。[mFR 系统](https://doi.org/10.1145/2986035.2986038) · [5×4 格卡与透视校正](https://doi.org/10.1109/GlobalSIP.2017.8308685) · [本地来源与摘要校验](../runs/acetada_card_geometry_v1/sources.json)

## 区域、训练与验证

- **格卡自动定位。** 在完整 RGB 图上提取凸四边形，对四种旋转逐一透视展开，使用八个彩色色块和六个白色位置核对布局。100 张中检出 99 张。逐张查看绿色轮廓后，99 张都圈在格卡上，剩余一张照片未见格卡。此次视觉核查仅评位置，没有人工角点真值。[四角坐标](../runs/acetada_card_geometry_v1/development_cards.json) · [前 25 张叠图](../runs/acetada_card_geometry_v1/card_detection_qa_0.jpg)
- **人工框条件。** 原数据没有发布逐菜框或掩膜。本实验逐张在全部 53 个目标上标出可见水果的矩形，再以固定 HSV 规则提取框内红、橙、黄、绿等有色像素。逐张检查裁剪确认均对准水果，局部含碗沿、遮挡或相邻饮品，浅色果肉和极暗莓果也可能漏计。这些矩形没有包含大面积桌面。[人工框](../scripts/acetada_fruit_rois.json) · [第 1–30 项裁剪](../runs/acetada_card_geometry_v1/fruit_roi_qa_0.jpg) · [第 31–53 项裁剪](../runs/acetada_card_geometry_v1/fruit_roi_qa_30.jpg)
- **自动框条件。** 冻结 Grounding DINO Tiny，用同一英文提示 `fruit salad.`、框阈值 0.25 和文本阈值 0.20 独立推理全部 100 张，取最高分框，执行同一取色规则。开发组人工框只用于计算定位 IoU，错框仍计入克数误差。模型输出于读取框真值或称重表之前保存。[模型来源](https://huggingface.co/IDEA-Research/grounding-dino-tiny) · [逐照检测输出](../runs/acetada_card_geometry_v1/auto_fruit_detections.json)
- **克数标定。** 每轮留出一名参与者及其整张照片。各面积条件仅用其他有完整特征的参与者拟合 `log(克数) = 截距 + 斜率 × log(面积)`，使用预设 soft-L1 损失。在同一张缺卡图上，各面积条件统一回退到其余参与者同菜实称中位数。此处各折均取自开发集。开发组 100 张图的原像素摘要均唯一，4,950 对 64 位 dHash 的最小距离为 10。[人工框预测](../runs/acetada_card_geometry_v1/development_participant_out_predictions.json) · [自动框预测](../runs/acetada_card_geometry_v1/auto_fruit_predictions.json) · [独立复算](../runs/acetada_card_geometry_v1/verification.json)

## 开发组的 53 名水果沙拉参与者

| 方法 | 人工水果框 MAE（g） | 自动水果框 MAE（g） |
|---|---:|---:|
| 其余参与者同菜中位数 | 51.41 | 51.41 |
| 原图可见有色像素 | 48.37 | 51.29 |
| 有色像素 / 同图格卡投影面积 | 45.98 | 45.67 |
| 将可见有色像素投影到格卡平面 | 40.14 | 46.80 |

自动框下，格卡面积比的 WAPE 为 21.49%，对原图像素的 MAE 配对差为 −5.61 g，按人重采样 10,000 次的 95% 区间为 [−10.21, −1.02] g。对同菜中位数的差为 −5.73 g，区间为 [−11.83, +0.07] g。人工框下桌面投影的点估计最低，52 张有卡照片相对原图像素的差为 −8.39 g，区间为 [−18.88, +1.79] g。区间来自现有折外预测的配对重采样，未重新训练每次 bootstrap。[人工框成绩](../runs/acetada_card_geometry_v1/result.json) · [自动框成绩](../runs/acetada_card_geometry_v1/auto_fruit_result.json)

自动框在 53 张有标签图上均给出结果，其中 33 张与人工内容框的 IoU 达 0.5，中位 IoU 为 0.661。47 张菜单无水果沙拉的图也全部出框。补充检查中，将门槛设为其余阴性参与者最高分的 90% 分位数，53 张有标签图全部被拒，所有重量都回退到 51.41 g MAE 的同菜先验。因此这组改进以已知菜名为前提，开放场景的逐菜识别仍缺少可用的拒识能力。[定位与拒识复算](../runs/acetada_card_geometry_v1/verification.json)

## 正式留出的 50 名参与者

2026-11-26 北京时间 11:42:56，在读取留出 RGB 计划之前，用 53 个开发水果沙拉目标得到同菜先验 **214.2 g**。两个面积模型沿用相同的 52 条有效开发行、对数拟合、soft-L1 损失和几何回退规则。冻结记录保存拟合系数、训练项目、模型修订号、模型文件、开发数据和推理代码的 SHA-256。主比较预设为格卡面积比减同框原始面积，另与同菜中位数比较。[冻结记录](../runs/acetada_reserved_fruit_v1/freeze.json) · [冻结摘要](../runs/acetada_reserved_fruit_v1/freeze_receipt.json)

随后在单个 CPU 进程上对全部 50 张餐前 RGB 逐张执行相同提示、阈值、框裁剪、格卡定位和框内取色。11:45:17 锁定所有图的检测框、格卡、有效几何以及三个克数预测，11:45:35 才读取菜单中精确标作 `Fruit salad` 的 27 项称重。27 项均逐项对回原始 CSV 的参与者、餐前照片、菜名与 `before_portion_g`。其余 139 项克数未被解码。50 张照片都已用于本次正式评估，各照片及解封的目标编号均有记录。[逐图预测](../runs/acetada_reserved_fruit_v1/predictions.json) · [预测摘要](../runs/acetada_reserved_fruit_v1/prediction_lock.json) · [照片使用清单](../runs/acetada_reserved_fruit_v1/photo_usage.json)

| 方法 | 全部 27 名阳性 MAE（g） | 绝对误差中位数（g） | WAPE |
|---|---:|---:|---:|
| 自动水果框的有色像素 / 格卡投影面积 | 43.20 | 29.42 | 20.41% |
| 同一自动框内的原始有色像素 | 39.64 | 34.58 | 18.73% |
| 开发组同菜中位数 | 35.04 | 26.90 | 16.56% |

以各参与者的配对绝对误差之差计算，格卡比减原始面积的 MAE 差为 **+3.56 g**，95% 区间为 **[−5.83, +14.21] g**。格卡比减同菜中位数为 **+8.16 g**，95% 区间为 **[−4.54, +23.39] g**。两个差值的点估计均表示格卡法误差较大，两个区间均跨零。区间使用固定预测，按参与者有放回重采样 10,000 次，种子为 20261126。[逐项核分](../runs/acetada_reserved_fruit_v1/scored_fruit.json) · [配对计算](../runs/acetada_reserved_fruit_v1/result.json)

检测器在 27/27 张有水果沙拉的图和 **23/23 张菜单无水果沙拉的图（100%）** 上都给了框。格卡检出 49/50 张，27 张阳性均有有效几何，全部进入分母。数据未提供留出框真值，出框比例不能衡量框的位置准确度。该结果限于菜单已知、画面带格卡的受控供餐照片。本次结果仅作研究记录。[逐图留出记录](../runs/acetada_reserved_fruit_v1/photo_usage.json) · [正式成绩](../runs/acetada_reserved_fruit_v1/result.json)

## 复现

在项目根目录依次运行以下命令。自动框推理复用项目内已有权重，运行时 100 张开发图均在 CPU 上处理。

```sh
.venv-sitting-posture/bin/python scripts/study_acetada_card_geometry.py
.venv-sitting-posture/bin/python scripts/study_acetada_auto_fruit.py
.venv-sitting-posture/bin/python scripts/verify_acetada_card_geometry.py
```

正式留出的首次运行分为 `evaluate_acetada_reserved_fruit.py freeze`、`evaluate_acetada_reserved_fruit.py predict`、`score_acetada_reserved_fruit.py` 三步。冻结记录和锁定预测均使用独占创建，以保留首次运行的摘要。要校验现有产物，在项目根目录运行以下命令，仅复核已解封的 27 项。

```sh
.venv-sitting-posture/bin/python scripts/score_acetada_reserved_fruit.py --verify
```
