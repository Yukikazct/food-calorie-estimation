# FPB 官方测试集逐图网页复核

FPB 上游公开结果表报告 YOLOv12-S 在完整官方 test 上的重量 MAE 为 **90.95 克**。这次将官方 test 的全部 2,196 个原始 RGB 文件通过现有产品 FPB 菜单上传。2,124 种不同文件内容各上传一次，最终按 2,196 个官方文件名逐一恢复对应标签。编号、菜单、框和实称都没有进入请求。每图都使用同一份已部署的 S 检测器及 25/75 融合回归头，预处理、NMS、输出上限、上传限制和小框过滤均沿用网页代码。[上游原始结果表](https://github.com/IS2AI/Multitask-Food-Portion-Estimation/blob/307a903d49ab073ed83f01c527981aafe5da59b3/assets/training_results.png) · [网页评估方案](../runs/fpb_official_test_web_v1/plan.json) · [上游固定测试清单](../runs/fpb_official_test_replay_v1/inventory.json)

作者的重量评估先在每个真框中心 50 个原图像素之内寻找最近预测框，再计算这些匹配的克数 MAE。这个规则允许类别不同，也有可能将一个预测框分给两个真值。另按同类、IoU 至少 0.5 做一对一匹配，报告可定位份数及误差；在所有标注份量均为正值的照片上，进一步将漏掉的真值克数和误报框的预测克数全额计入。官方 test 按数据集文件名加权，同一食物可有不同拍摄视角。来源组及实称与上游训练划分有重合，项目自身训练也涉及其中部分来源组。[作者原始评分代码](https://github.com/IS2AI/Multitask-Food-Portion-Estimation/blob/307a903d49ab073ed83f01c527981aafe5da59b3/calculate_weight_MAE.py) · [相同条件的本地评分](../scripts/score_fpb_official_test_native.py)

## 真正从网页返回的克数

按官方文件名计，**2,042/2,196 张**得到至少一处克数。2,068 张上传成功，其中 26 张无框。其余 128 条文件记录对应 80 种不同图片内容，均因超过网页 2,000 万像素上限返回 HTTP 400。把这些原图保留在分母中，按实际无框处理。全部 2,738 个返回框均给出了原版和融合克数，无候选截断、无小框过滤、无重试。[全部 HTTP 响应校验与计数](../runs/fpb_official_test_web_v1/http_coverage.json) · [按文件、图片与回包拆分的封存索引](../runs/fpb_official_test_web_v1/prediction_lock.json)

| 相同网页输入、自动框和分母 | 可评分份数 | 原 FPB 克数 | 项目融合克数 | 融合减原版，按来源组配对 95% 区间 |
|---|---:|---:|---:|---:|
| 作者 50 像素中心配对，MAE | 2,445 | 87.86 克 | **82.28 克** | −5.57 克，−12.15 至 +0.41 |
| 同类、IoU ≥ 0.5 一对一配对，MAE | 2,076 | 90.09 克 | **83.03 克** | −7.06 克，−14.56 至 −0.30 |
| 全部实称为正的 2,123 张，含漏报和误报的误差/份 | 2,562 | 150.07 克 | **142.57 克** | −7.50 克，−13.34 至 −1.91 |

作者中心配对的 2,445 份中有 428 份最近框的类别与真值不同。在克数全部为正的 2,123 张中，严格同类配对成功 1,980 份、漏报 582 份，另有 540 个误报框。作者口径下产品融合 MAE 的点值比发表值 90.95 克低 8.67 克；上表同框原版 87.86 克使用网页方形输入、0.45 NMS 与 12 框上限，与作者发布的默认检测流程仍有差异。本次按组重采样得到的同框中心 MAE 差值区间包含零。严格定位、以及完整图含漏误这两个口径则均显示改进。[同口径克数、分母及分组区间](../runs/fpb_official_test_web_v1/score.json)

复跑时先依照上游数据清单准备原图并启动带权重的网页，在指定环境运行以下命令。结果保存在本地 `runs/`。

```sh
.venv-sitting-posture/bin/python scripts/replay_fpb_official_test_web.py --port 8816 --wait-for-images
.venv-sitting-posture/bin/python scripts/verify_fpb_official_test_web.py
.venv-sitting-posture/bin/python scripts/score_fpb_official_test_native.py \
  --predictions runs/fpb_official_test_web_v1/predictions_by_sha256 \
  --digests runs/fpb_official_test_web_v1/prediction_digests.json \
  --output runs/fpb_official_test_web_v1/score.json
```
