# DFood-TJ 同图自动报菜和估重对照

从原有 DFood-TJ 开发组复用 13 人的 89 餐和 360 个逐菜实称记录。FPB 和 FoodCal 使用同一批原始照片。FoodLMM 执行成本较高，推理前按固定的照片 ID 哈希从每人挑一餐，共 13 餐、54 份，再从同图 FoodCal 结果取对应行。三者都从同一来源的原始 RGB 照片读取，执行各自的图像预处理。模型输入均无目标菜名、裁框、掩膜和克数，FoodCal 使用已冻结的区域与整盘联合预测与照片检索估重。对照只使用开发组，校准组和最终留出均未开启。FoodCal 曾用同源中餐训练，公开权重的训练菜品和任务设置不同。[冻结协议与图像哈希](../runs/dfood_external_auto_portions_v1/protocol.json) · [FoodCal 训练和结果](从餐盘照片到逐菜热量.md) · [FPB 样本](../runs/dfood_external_auto_portions_v1/fpb_inputs.json) · [FoodLMM 样本](../runs/dfood_external_auto_portions_v1/foodlmm_inputs.json)

开发图没有完整的逐菜区域真值，按同一张图内的菜名对齐。固定映射以英文或中文菜名做 Unicode、大小写、分隔符和空格规范化，合并同图同名的正克数。错漏计入每份克差，匹配菜品使用绝对克差，漏报使用实称克数，多报使用预测克数，三项之和除以全部实称菜数。一并计算外部模型减 FoodCal 的差值，以参与者为单位配对重采样 4,000 次，给出 95% 区间。范围内没有实称项的照片仍可产生误报，重采样仅排除实称数为零的抽样。[菜名映射](../runs/dfood_external_auto_portions_v1/class_match.json) · [评分实现](../scripts/compare_dfood_external_auto_portions.py) · [配对复算](../scripts/verify_dfood_external_auto_portions.py)

## FPB

FPB 使用作者公开的 YOLOv12-S 权重，在 138 个以中亚菜品为主的固定类别中检测并估重。在一张真实食物图上，转换到本机 safetensors 后的原始网络输出与作者权重一致，最大绝对差为 0。推理沿用置信度 0.25 和 NMS IoU 0.45。[上游实现](https://github.com/IS2AI/Multitask-Food-Portion-Estimation/tree/307a903d49ab073ed83f01c527981aafe5da59b3) · [权重转换](../models/fpb-food-weight/provenance.json) · [推理记录](../runs/dfood_external_auto_portions_v1/fpb_receipt.json)

| 范围 | 实称项 | FPB 命中 / 多报 / 漏报 | FoodCal 命中 / 多报 / 漏报 | FPB 每份克差 | FoodCal 每份克差 | 差值及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全词表 | 360 | 3 / 139 / 357 | 209 / 34 / 151 | 224.68 克 | 76.39 克 | +148.30 克［+129.29，+164.99］ |
| 共同词表 | 20 | 3 / 0 / 17 | 16 / 3 / 4 | 132.78 克 | 66.05 克 | +66.73 克［−19.94，+95.37］ |
| 白米饭 | 18 | 3 / 0 / 15 | 16 / 3 / 2 | 135.42 克 | 61.28 克 | +74.15 克［−26.50，+108.88］ |

两套词表可精确对齐的类别为白米饭、菠菜和鸡蛋。两者都漏报两份菠菜，样本没有鸡蛋实称，两者均未报鸡蛋。共同词表和白米饭均在全部 89 张图计分，其中 71 张没有相应实称项。双方同时识别出的三份白米饭来自两位参与者，FPB 的匹配后克数 MAE 为 24.88 克，FoodCal 为 9.33 克。该条件结果只覆盖三份，白米饭和共同词表的综合差值区间均包含零。全词表差异包含中餐菜名覆盖差异。[逐图原始输出](../runs/dfood_external_auto_portions_v1/fpb_predictions.jsonl) · [各词表评分](../runs/dfood_external_auto_portions_v1/fpb_result.json) · [配对区间及共同命中条目](../runs/dfood_external_auto_portions_v1/fpb_paired_audit.json)

## FoodLMM

使用作者发布的 FoodLMM-Chat 权重和 Nutrition5k 数据代码中的首个 Q2 原始提示，请模型列图中配料及其热量、脂肪、碳水和蛋白质。作者的 Q2 答案模板为每个配料名关联一个 `[MASSn]`。本机将原语言模型及质量头的张量原样转换为 safetensors，以 MLX 运行未量化的 BF16 语言权重，视觉侧以原版 CLIP 权重和 FP16 后端执行。贪心生成最多 512 个新 token，克数来自模型在自由生成标记位置的原质量头。[模型卡](https://huggingface.co/Yueha0/FoodLMM-Chat/tree/a349a7fb973a6064bb096406ec95bb1a2584759a) · [作者提问](https://github.com/YuehaoYin/FoodLMM/blob/b1c52d8ea94ef19e4801dbb5a13673732bafce27/utils/nutrition5k_dataset.py#L91-L103) · [作者答句模板](https://github.com/YuehaoYin/FoodLMM/blob/b1c52d8ea94ef19e4801dbb5a13673732bafce27/utils/nutrition5k_dataset.py#L17-L25) · [生成协议](../runs/dfood_external_auto_portions_v1/foodlmm_q2_protocol.json) · [语言权重校验](../runs/dfood_external_auto_portions_v1/foodlmm_weight_receipt.json) · [视觉处理校验](../runs/dfood_external_auto_portions_v1/foodlmm_clip_receipt.json)

冻结的首轮解析只读出 83 项。随后用作者的两种答句结构重绑原文中的名称和标记，保留名称里的括号和限定词，沿用同一批生成标记及克数。最终 119 个标记均可定位到名称，Q2 多行格式 84 个，Q0 单行格式 35 个，增补 36 项。7 条回答到达 512 token 上限，已完整输出的菜名与重量全部计分。另 6 条正常结束，4 条用 Q0 单行句式。所有已绑定克数均为正。同一餐出现同名时，累加为一项。[冻结首轮生成原文和重量](../runs/dfood_external_auto_portions_v1/foodlmm_predictions.jsonl) · [两种答句的重绑规则](../runs/dfood_external_auto_portions_v1/foodlmm_author_format_audit_v2/binding_rules.json) · [逐图绑定核验](../runs/dfood_external_auto_portions_v1/foodlmm_author_format_audit_v2/binding_audit.json)

| 同图 13 餐、54 项实称 | 报出 | 命中 | 多报 | 漏报 | 含错漏每份克差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FoodLMM，首轮解析与精确菜名 | 78 | 0 | 78 | 54 | 182.45 克 |
| FoodLMM，两种答句与精确菜名 | 114 | 0 | 114 | 54 | 203.89 克 |
| FoodCal，冻结输出 | 35 | 28 | 7 | 26 | 89.44 克 |

修正解析后按原词典计分，FoodLMM 减 FoodCal 的每份克差为 +114.44 克，配对 95% 区间为 +91.40 至 +141.59 克。FoodLMM 的配料输出与 DFood-TJ 的成品菜标签粒度不同，原词典也将 `White rice` 与 `Rice` 视为不同字符串。这个结果记录了严格匹配规则的表现。[首轮评分](../runs/dfood_external_auto_portions_v1/foodlmm_result.json) · [修正解析评分](../runs/dfood_external_auto_portions_v1/foodlmm_author_format_audit_v2/foodlmm_result.json) · [配对复算](../runs/dfood_external_auto_portions_v1/foodlmm_author_format_audit_v2/foodlmm_paired_audit.json)

### 白米饭同义词敏感性

将 `White rice` 和 `白米饭` 都归入原词典的 `Rice`／`米饭`。这一项是本轮唯一审定的同义映射。糙米饭、杂粮饭、炒饭及其他名称继续按原精确词典处理。FoodLMM 触发 `White rice` 映射 10 次，全部来自已归属的生成克数。13 张照片均参与评分，其中 10 张没有实称白米饭。[同义映射规则](../runs/dfood_external_auto_portions_v1/foodlmm_author_format_audit_v2/white_rice_alias_rules.json) · [完整复算](../runs/dfood_external_auto_portions_v1/foodlmm_author_format_audit_v2/white_rice_alias_sensitivity.json)

| 范围 | 实称项 | FoodLMM 命中 / 多报 / 漏报 | FoodCal 命中 / 多报 / 漏报 | FoodLMM 每份克差 | FoodCal 每份克差 | 差值及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 白米饭 | 3 | 3 / 7 / 0 | 3 / 1 / 0 | 201.58 克 | 99.67 克 | +101.92 克［+34.88，+342.10］ |
| 全词表，含白米饭同义词 | 54 | 3 / 111 / 51 | 28 / 7 / 26 | 194.69 克 | 89.44 克 | +105.24 克［+77.92，+135.94］ |

两边都认出 3 份实称白米饭。对这 3 份的重量预测，FoodLMM 的 MAE 为 97.83 克，FoodCal 为 52.00 克。白米饭实称仅来自 3 人，计入误报后的配对区间也较宽。其余菜仍有成品菜与配料的语义差异，全词表数字仅用于比较这一菜名和评分规则下的输出。[三份共同命中及预测克数](../runs/dfood_external_auto_portions_v1/foodlmm_author_format_audit_v2/white_rice_alias_sensitivity.json)

## Food-R1 的公开任务范围

Food-R1 论文 §5.3 及附录 C.2 将开放配料识别、整餐营养和给定名字的配料营养作为不同任务。指定配料称重已另用作者公开权重复跑。本次同图无菜名任务只对照有对应输出的 FPB 和 FoodLMM。[Food-R1 论文 §5.3](https://arxiv.org/html/2606.04986v1#S5.SS3.SSSx4) · [指定配料复跑](Food-R1公开权重已知配料复跑.md)

## 复跑和复算

已有官方模型资产和本地转换依赖时，可以在新目录重跑冻结的样本和推理。FPB 使用 CPU，FoodLMM 使用本机的 MPS 视觉与 MLX 语言后端。[FPB 和评分入口](../scripts/compare_dfood_external_auto_portions.py) · [FoodLMM 入口](../scripts/replay_foodlmm_automatic_q2.py)

```sh
out=runs/dfood_external_auto_portions_replay
.venv-sitting-posture/bin/python scripts/compare_dfood_external_auto_portions.py plan --output "$out"
.venv-sitting-posture/bin/python scripts/compare_dfood_external_auto_portions.py fpb --output "$out" --device cpu
.venv-sitting-posture/bin/python scripts/compare_dfood_external_auto_portions.py score-fpb --output "$out"
.venv-sitting-posture/bin/python scripts/verify_dfood_external_auto_portions.py fpb --output "$out"
.venv-sitting-posture/bin/python scripts/replay_foodlmm_automatic_q2.py export --output "$out"
.venv-sitting-posture/bin/python scripts/replay_foodlmm_automatic_q2.py patches --output "$out"
.venv-sitting-posture/bin/python scripts/replay_foodlmm_automatic_q2.py infer --output "$out"
.venv-sitting-posture/bin/python scripts/compare_dfood_external_auto_portions.py score-foodlmm --output "$out"
```

下面的命令直接复核本报告归档的 FoodLMM 生成原文，输出到临时目录。[答句语法复核](../scripts/audit_foodlmm_q2_answer_formats.py) · [白饭同义词复算](../scripts/audit_foodlmm_q2_rice_aliases.py)

```sh
audit_dir=$(mktemp -d)
.venv-sitting-posture/bin/python scripts/audit_foodlmm_q2_answer_formats.py freeze --output "$audit_dir/author"
.venv-sitting-posture/bin/python scripts/audit_foodlmm_q2_answer_formats.py bind --output "$audit_dir/author"
.venv-sitting-posture/bin/python scripts/compare_dfood_external_auto_portions.py score-foodlmm --output "$audit_dir/author"
.venv-sitting-posture/bin/python scripts/verify_dfood_external_auto_portions.py foodlmm --output "$audit_dir/author"
.venv-sitting-posture/bin/python scripts/audit_foodlmm_q2_rice_aliases.py audit --output "$audit_dir/white_rice.json"
```

## 98 餐历史留出上的 FPB 与网页集合模型

新模型在验证前已选定。将冻结的两种模型分别作用于 12 人的 98 张原图。FPB 的可直接对齐词表仍为白米饭、菠菜、鸡蛋，所有无相应菜的照片也保留误报。三种菜合计 29 份实称，网页模型命中 25 份、多报 12 份、漏 4 份，FPB 命中 1 份、多报 1 份、漏 28 份。按全部实称分摊，计入错漏后的每份克差为网页 101.41 克、FPB 128.99 克，按 12 人配对重采样的差值区间为 −60.30 至 +13.89 克。双方都报对的仅一份米饭。12 份米饭中网页命中 10 份却另有 11 次误报，看米饭的全部克差反而略高于 FPB（220.75 和 216.73 克）。[冻结比较条件](../runs/dfood_set_prediction_heldout_fpb_v1/protocol.json) · [逐范围结果](../runs/dfood_set_prediction_heldout_fpb_v1/scored.json)

把全部 376 份实称菜及任一模型的所有误报都计入，网页模型为 82.50 克，FPB 为 211.83 克。FPB 报出了 26.43 千克无法和中餐词表对应的估计份量，缺少可核实的对应菜谱。排除与既有市场评测名单相关的餐次后，69 餐只剩 13 份共同词表内的真值，全为鸡蛋，两种模型没有共同命中的份。这里的词表差异及小分母限制了跨菜系的准确率比较。[两套输出与原始称重摘要](../runs/dfood_set_prediction_heldout_fpb_v1/score_lock.json) · [中餐两个模型的逐菜与热量确认](中餐混盘历史留出98餐确认.md)
