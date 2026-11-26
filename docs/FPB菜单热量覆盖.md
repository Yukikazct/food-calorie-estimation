# FPB 逐菜菜单能为多少真实菜品换算热量

2026 年 11 月 26 日，将已封存的 FPB 逐菜网页检测结果逐图提交给真实的热量接口。在 85 张照片、27 个来源组的 **255 份有效实称菜品**中，15 份同时满足同类别、位置吻合、可采用的估计克数和同名营养来源，覆盖 **5.88%**。这 15 份来自 12 张图、8 个来源组。4 张图上的全部标注菜品都能完成该流程。[完整统计](../runs/fpb_menu_energy_coverage_v1/metrics.json) · [逐份克数与营养来源](../runs/fpb_menu_energy_coverage_v1/confirmed_portions.json)

## 从照片到确认条目

85 张图沿用此前冻结的外部 FPB 验证队列，照片涵盖对同一组食物的多次拍摄。菜名、框和估计克数来自该批 RGB 经正式网页检测接口的既有输出。随后模拟用户从页面选择首个有来源的同名营养条目，采用页面显示的一位小数融合克数并确认。缺少来源的候选保留为暂不估算。每张图都实际请求一次本机 `/api/estimate-meal`，完成请求并封存响应后再与 FPB 原始标注配对。[已封存的检测结果](../runs/fpb_menu_web_v1/http_final/lock.json) · [同名来源规则](../scripts/replay_fpb_open_web.py) · [逐图提交与原始响应](../runs/fpb_menu_energy_coverage_v1/responses.json)

| 页面候选处理结果 | 照片数 | 接口结果 |
| --- | ---: | --- |
| 全部候选都可换算 | 4 | 4 次返回完整候选合计 |
| 部分候选可换算 | 8 | 8 次仅合计已确认条目 |
| 有检测框，全部缺少同名来源 | 62 | 62 次返回已估 0 项，热量留空 |
| 没有检测框 | 11 | 11 次空列表边界请求返回 HTTP 400；网页没有可提交的条目 |

其余 74 个含候选的请求全部返回 HTTP 200。逐项复算确认了 17 条营养引用、输入克数及每百克能量乘积，并核对接口合计使用未舍入的逐项结果，最后统一保留两位小数。[分图状态](../runs/fpb_menu_energy_coverage_v1/photo_coverage.json) · [算术及来源复核](../runs/fpb_menu_energy_coverage_v1/independent_verification.json)

## 用实称框检查候选是否正确

全批有 260 个标注框，其中 255 个有有效克数。246 个自动候选先按 FPB 类别相同且 IoU 至少 0.50 做一对一分配，优先匹配最多份数，再最大化总 IoU。206 个候选配到同类真框，205 个有正实称，1 个缺有效实称。其余 40 个候选中，36 个预测类别在该图真值中没有出现，4 个在图中有同类食物但框的位置未达门槛。50 份有正实称的菜没有合格候选。[完整逐菜定位与份量评测](FPB全量逐菜同图复核.md) · [独立配对复算](../scripts/verify_fpb_menu_energy_coverage.py)

| 本机菜单名称 | 确认并获得热量参考的预测 | 同类别、框及实称都吻合 | 在命中项上使用一位小数估克的 MAE |
| --- | ---: | ---: | ---: |
| 冰淇淋 | 1 | 1 | 6.50 克 |
| 白粥 | 9 | 9 | 184.85 克 |
| 鸡蛋 | 5 | 3 | 30.50 克 |
| 汉堡 | 2 | 2 | 62.75 克 |
| 合计 | 17 | 15 | **125.81 克** |

余下两个被模拟确认的鸡蛋，其照片确有鸡蛋，预测框和同类真框的 IoU 分别为 0.322 和 0.452。两项都能从界面得到热量，位置核对未通过。从目标份数看，另有 **190 份**实称菜已被检测正确且有估重，卡在同名营养来源。已有的 205 份正确估重中，15 份可按这条固定规则换算。[逐份复核](../runs/fpb_menu_energy_coverage_v1/confirmed_portions.json) · [定位错误明细](../runs/fpb_menu_energy_coverage_v1/independent_verification.json)

36/85 张照片（23 个来源组）上的**全部标注框**均识别正确，且没有额外预测框。其中 4 张（3 个来源组）还满足所有菜品均有有效实称、估计克数及可选同名营养来源。照片级候选“全部可换算”先只检查页面候选；本次再与全部标注逐一比对，两种口径刚好都是 4 张。[分图覆盖](../runs/fpb_menu_energy_coverage_v1/photo_coverage.json)

FPB 提供逐菜克数，缺少逐餐实测热量。此次验证的是选定外部营养参考后的换算流程。以一份实称 125 克的冰淇淋为例，网页采用 131.5 克，按 USDA 所列四种冰淇淋每百克 180 至 249 千卡，接口返回 236.70 至 327.44 千卡。这个范围反映所选参考食物的能量密度差异。白粥采用香港食物安全中心参考，鸡蛋采用 DFood-TJ 参考，汉堡采用 USDA 参考。[USDA 冰淇淋](https://fdc.nal.usda.gov/food-details/167575/nutrients) · [香港食物安全中心](https://www.cfs.gov.hk/resources/Nutrient%20profiles_FRL.xlsx) · [DFood-TJ](https://doi.org/10.57760/sciencedb.28012) · [USDA 汉堡](https://fdc.nal.usda.gov/food-details/2706920/nutrients)

复跑时，使本机服务版本与封存检测响应中的 `implementation_sha256` 一致，并选用新输出目录。

```sh
energy_run="runs/fpb_menu_energy_coverage_recheck"
.venv-sitting-posture/bin/python scripts/audit_fpb_menu_energy_coverage.py collect --port 8815 --output "$energy_run"
.venv-sitting-posture/bin/python scripts/audit_fpb_menu_energy_coverage.py score --output "$energy_run"
.venv-sitting-posture/bin/python scripts/verify_fpb_menu_energy_coverage.py --output "$energy_run"
```
