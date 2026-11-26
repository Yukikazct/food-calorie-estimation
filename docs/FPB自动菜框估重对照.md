# FPB 自动菜框估重对照

使用同一张 RGB、同一组自动检出的类别与框，比较 FPB 原版克数、项目的整图与局部区域回归头，以及两者的固定融合。回归头只读 RGB 整图、自动框裁图和框几何。没有提供人工菜框、实称总重或参考物。[FPB 上游实现](https://github.com/IS2AI/Multitask-Food-Portion-Estimation/tree/307a903d49ab073ed83f01c527981aafe5da59b3) · [项目回归头来源](逐框重量留出评估.md) · [对照协议](../runs/fpb_detected_mass_v2/protocol.json)

检测沿用 FPB 适配器的置信度 0.25、NMS IoU 0.45。按同类别、IoU 至少 0.50 做一对一匹配，优先匹配数最多，同数时取总 IoU 最大。按开发 MAE 从五个融合比例中选出 FPB 占 25%、项目回归头占 75%，外部评分前锁定。开发样本源自 FPB 官方 train，也曾用于项目回归头选择。外部样本来自 FPB 官方 val，已对全部 1,717 张项目 FPB 原图排查字节、解码像素、菜品及份量组、称重向量和近重复。这批样本可能曾用于上游验证。[开发选型记录](../runs/fpb_detected_mass_v2/selection.json) · [外部样本与排重](../runs/multidomain_food_mass_v1/fpb_official_external/protocol.json)

## 逐菜估重

| 样本 | 自动匹配且有有效实称 | FPB 原版 MAE | 固定 25% FPB + 75% 项目回归头 | 误差降幅 |
| --- | ---: | ---: | ---: | ---: |
| 项目开发，269 张图、68 组 | 380 | 104.99 克 | 76.22 克 | 27.4% |
| FPB 官方 val 外部样本，85 张图、27 组 | 205 | 137.92 克 | 113.07 克 | 18.0% |

外部样本按来源组等权的 MAE 由 125.88 降至 99.62 克，绝对误差 P90 由 292.45 降至 248.04 克。以来源组进行配对重采样，融合减原版的平均误差差值 95% 区间为 −36.88 至 −12.93 克。纯项目回归头的逐菜 MAE 为 112.54 克，仍保留按开发集冻结的 25/75 方案。[开发指标](../runs/fpb_detected_mass_v2/development.json) · [外部指标](../runs/fpb_detected_mass_v2/external.json) · [逐框原始记录](../runs/fpb_detected_mass_v2/external_predictions.json)

260 个上游菜框里匹配 206 个、漏检 54 个。246 个自动框中有 40 个误框，11 张图无任何返回。官方文件存在 5 个负克数标签，保留其框以考核检测，仅以正克数标签评分，其中 205 个自动匹配同时有两种估重输出。80 张所有菜框都有正实称的图中，按原始自动框相加，含误检、漏检与空返回，整图总量 MAE 从 396.31 降到 324.39 克。按菜品和份量组更严格筛查官方 test 后，4 个新组的 72 张图均与官方 train/val 重复完整菜名和克数向量，本轮使用上述单独审核的官方 val 样本。[官方 test 重复审计](../runs/direct_mass_models_v1/vlm/fpb_official_test/overlap_audit.json)

在 112 份实称至少 250 克的外部匹配菜品上，MAE 从 205.09 降至 167.08 克，平均偏差仍为 −155.33 克。改进覆盖 FPB 的中亚菜品与拍摄场景。常见中餐混盘仍缺少在同等输入条件下的独立成功结果。完成本表的原始研究后，网页已把冻结的 25/75 融合作为可选参考，单张照片需实际通过开放名称、位置与同名营养来源核对，采用后仍逐项确认。冻结预测和统计可直接复算。[复算记录](../runs/fpb_detected_mass_v2/replay.json) · [独立核验](../runs/fpb_detected_mass_v2/independent_verification.json)

```sh
.venv-sitting-posture/bin/python scripts/study_fpb_detected_mass.py replay
```

## 同一批图的网页覆盖

85 张图上重跑生产 CPU 的原版与融合头，205 个有正实称且已按同类与位置配对的框保持 137.92 → 113.07 克。完整开放网页对同一批照片另外运行 Qwen 识别，得到 217 个区域。只有 5 个区域与 FPB 同时匹配菜名及唯一位置，1 枚鸡蛋进一步通过同名营养参考，并与真框吻合。全部 255 个正实称项中，可采用融合克数计算有来源热量的为 1 个。逐框 MAE 的 205 项和网页覆盖的 1 项分别给出各自分母。[完整检测、语言、营养分层结果](FPB融合估重网页验收.md) · [CPU 复核](../runs/fpb_fusion_web_v1/cpu_external/verification.json)
