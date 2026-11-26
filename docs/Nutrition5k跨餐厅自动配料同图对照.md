# 跨餐厅的全自动配料识别、估重和热量

只给一张俯拍 RGB 照片，两种方法分别报告照片里有哪些配料、各有多少克。48 个 Café 2 餐盘共含 **341 项克数大于零的配料记录**。FoodCal 在 16 张图报告了 27 项，命中 16 项；公开的 FoodLMM 在 38 张图报告了 143 项，命中 47 项。两者都没有完整识别任何一餐。这个任务要求从零发现名称，与先告知模型三个配料名时的成绩分开统计。[单图输入清单](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/foodlmm_inputs.json) · [三个已知名称的独立对照](Nutrition5k跨餐厅与侧视独立样本.md)

作者的数字秤逐次记录加到盘中的食物增量，精度约 ±1 g。单种原料可直接记录，按固定食谱制作的成品则按配方折算各配料克数。48 盘中有 81/341 条配料记录低于 1 g，8 条低于 0.01 g。最小的 0.001059 g 是配料表的记录值；照片可见性、真实成分比例和称量精度都可能影响极小配料的解释。[原论文采集方法，第 8906 页](https://openaccess.thecvf.com/content/CVPR2021/papers/Thames_Nutrition5k_Towards_Automatic_Nutritional_Understanding_of_Generic_Food_CVPR_2021_paper.pdf#page=4) · [逐条重量范围复核](../runs/ingredient_photo_portion_v1/unseen_sessions/four_way_score.json)

## 同一张照片怎样比较

48 张图分别来自 48 个录制时段，分布在 30 个 UTC 日期。Café 2 所有扫描的时间，比 Café 1 最后一条扫描晚至少 37.79 天。采用此前固定的照片清单，两个系统都没有得到来源克数、菜名、配料数量、名次和深度。查看完整答案之前，本地三个模型方案、训练选择、公开模型原始逐图输出和名称与克数绑定规则均已锁定。独立程序再逐行读取 Café 2 作者表，核对了 341 个原表克数、配料 ID 和作者 kcal/g。[取样与来源](Nutrition5k跨餐厅与侧视独立样本.md) · [评分协议](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/scoring_plan.json) · [独立评分](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/automatic_score.json)

- **FoodCal** 使用在 Café 1 训练的 DINOv2 图像特征与配料预测网络，预测名称的出现概率和克数。训练折外按“包含漏项和多报的克数误差”选择 `patch_bce`、18 轮及概率阈值 0.75。190 个训练名称覆盖这批照片中 286 个来源配料项；其余 55 项也保留在总分母。[训练比较](../runs/nutrition5k_automatic_ingredients_v1/selection.json) · [模型与阈值](../runs/nutrition5k_automatic_ingredients_v1/model.json) · [逐图预测锁](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/local_lock.json)
- **FoodLMM** 使用作者发布的 FoodLMM-Chat 语言权重与原质量头。使用作者 Nutrition5k 的 Q2 提问，模型自行生成名称和质量标记。按固定的 Q2/Q0 格式解析，最多生成 512 个新 token。48 图共生成 151 个质量标记，2 个无法绑定已生成名称，3 图触及长度上限。将同图同名项合并之后得到 143 份建议。只保留有结构化名称、暂不要求质量标记为正的复核，未找回额外命中。作者 Nutrition5k 训练清单的扫描和时段均与这 48 张图无交集；公开模型其他预训练阶段的逐图来源无法穷尽。[发布权重](https://huggingface.co/Yueha0/FoodLMM-Chat/tree/a349a7fb973a6064bb096406ec95bb1a2584759a) · [原始回答](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/foodlmm_predictions.jsonl) · [结果绑定记录](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/public_bound_lock.json) · [上游训练清单逐文件核对](../runs/nutrition5k_cafe2_external_v1/upstream_fooddialogues_membership.json)

名称匹配统一大小写与标点，优先精确命中作者词典，只允许末词在词典中具有唯一对应项的单复数转换；不把成品菜名与原料、具体做法与通用食材合并。第二种规则仅允许规范化的精确英语名称。两种规则对这批照片的真假阳性计数相同。[预先冻结词典](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/lexicon.json) · [严格名称敏感性](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/automatic_score.json)

## 从照片发现配料

| 方法 | 报告项数 | 命中 / 多报 / 漏项 | 精确率 | 召回率 | 微平均 F1 | 完全没有建议的餐盘 |
|---|---:|---:|---:|---:|---:|---:|
| FoodCal 已选局部模型 | 27 | 16 / 11 / 325 | 59.3% | 4.7% | 0.087 | 32/48 |
| FoodLMM 原权重 | 143 | 47 / 96 / 294 | 32.9% | 13.8% | 0.194 | 10/48 |
| FoodCal 全图对照 | 39 | 22 / 17 / 319 | 56.4% | 6.5% | 0.116 | 28/48 |
| FoodCal 非对称损失局部对照 | 23 | 13 / 10 / 328 | 56.5% | 3.8% | 0.071 | 32/48 |

按时段配对重采样 10,000 次，已选本地模型减 FoodLMM 的微平均 F1 差为 −0.107（95% 区间 −0.172 至 −0.047）。FoodLMM 对 55 个本地词表外目标命中 1 项，在 286 个词表内目标命中 46 项；本地模型的 16 项命中均来自词表内。因此，扩充词表只能解决部分漏项。更换为全图模型虽在这批数据上提高了召回，外部数据未参与模型或阈值重选。[逐盘识别和误差](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/automatic_per_photo.json) · [配对结果](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/automatic_score.json)

| 原表份量 | 真实项数 | FoodCal 命中 | FoodLMM 命中 |
|---|---:|---:|---:|
| 0 < 重量 ≤ 5 g | 159 | 11 | 10 |
| 5 < 重量 ≤ 25 g | 87 | 0 | 8 |
| 25 < 重量 ≤ 100 g | 75 | 5 | 21 |
| 重量 > 100 g | 20 | 0 | 8 |
| 每盘最重项（与前四行分别统计） | 48 | 2 | 14 |

已正确叫出名称的配料，占全部记录克数的份额为本地 3.4%、FoodLMM 31.9%，占来源热量的份额分别为 6.1%、33.8%。对大份主料的漏识会直接限制用户能否得到可用的逐菜热量。[事先固定的份量分组](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/coverage_audit_plan.json) · [分组计数与配对区间](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/coverage_audit.json)

## 估重和热量按什么分母计算

含错漏克数误差将已命中项的绝对克差、漏项的记录克数、多报项的预测克数相加，再除以同一批 341 个来源配料项。两系统共同命中的只有 **6 项、6 盘**，另报其配对 MAE。单独计算某系统自己命中的误差时，漏项没有虚构的克数估计，不进入这个条件 MAE。

| 范围与指标 | FoodCal 已选模型 | FoodLMM | 全部留空的基线 |
|---|---:|---:|---:|
| 含漏项与多报的绝对克差（g/来源配料项） | 24.12 | 28.44 | **23.95** |
| 所有漏项的记录克数之和 | 7,892.86 g | 5,560.13 g | 8,168.00 g |
| 所有多报的预测克数之和 | 221.86 g | 3,167.78 g | 0 g |
| 自己命中的克数 MAE（g） | 6.79（16 项） | 20.68（47 项） | — |
| 共同命中项的克数 MAE（g） | 17.38（6 项） | 8.50（6 项） | — |
| 真配料的重量误差导致的 kcal/来源配料项，含漏项 | 39.35 | 31.77 | 40.62 |
| 再计入有来源密度的多报，kcal/来源配料项 | 40.92 | 47.19 | 40.62 |
| 无法转换为热量的多报重量 | 0 g | 2.47 g | 0 g |

FoodCal 较 FoodLMM 少报，按含错漏克数口径相差 −4.33 g/真项（48 时段 95% 区间 −8.25 至 −0.44，以 30 个 UTC 日期重算为 −8.80 至 −0.28）。但本地仍高于完全不报的 23.95 g/项，且共同命中项上本地克数误差较大。相反，按所有真配料固定能量密度计，FoodCal 比 FoodLMM 多 7.58 kcal/真项（95% 区间 +3.80 至 +12.97）。把有来源的多报热量也算进去，本地减 FoodLMM 为 −6.27 kcal/真项（−12.74 至 +0.11）。两种热量指标分别回答漏掉的实际食物与额外虚报的贡献，均使用配料词典的 kcal/g。[按时段计分](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/automatic_score.json) · [按自然日重复比较](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/calendar_day_sensitivity.json)

严格名称规则下，FoodLMM 有 163.47 g 多报无法映射到来源密度；允许唯一单复数时只剩 2.47 g。词典覆盖不同会改变可计算热量的份额。当前照片场景适合显示候选名称供用户修正，空输出仍应允许手工补菜。把未经确认的全自动结果直接计入整餐，容易漏记大份食物。[完整词形对照及未换算量](../runs/nutrition5k_cafe2_auto_vs_foodlmm_v1/automatic_score.json)

可从封存的原始命名输出和来源克数重算全部 48 盘的两种词形规则、漏项、多报以及重量导致的热量误差。以下命令只读现有实验文件。

```sh
.venv-sitting-posture/bin/python scripts/verify_cafe2_portion_results.py automatic
```

## 同一张照片直接估整餐净重与热量

另取上述 48 盘原图，只给模型照片，比较它一次报告的整餐克数与热量。本地模型仍由 Café 1 的 1,873 张训练图选出；四折按采集时段和近重复分组，以逐图、逐时段等权的热量 MAE 各占一半选定结构与训练轮数。获选的 15 轮模型先预测整餐总重，再预测 190 项训练配料的预期重量份额，乘作者 kcal/g 后相加。中间份额用于推算总热量，不作为已经认出的菜名。另列训练中位数及 30 轮直接回归对照。训练集有一张作者标记为单独空盘、86 g、0 kcal 的记录，保留其原始标签。[本地训练与选择](../runs/cafe1_sourced_meal_energy_v1/selection.json) · [48 盘原始预测锁](../runs/cafe1_sourced_meal_energy_v1/cafe2_lock.json)

**整餐克数有 48 份官方真值，整餐热量栏的有效真值为零份。** 作者的 Café 2 文件中 238 行整餐 kcal 均填 0；本批餐盘的实称总重为 15–425 g，逐配料有克数和 kcal。把 341 条配料记录的克数乘原作者配料密度并逐盘相加，得到 48 盘的来源热量参考，范围 8.24–814.76 kcal、均值 288.56 kcal。另从原始菜品 CSV 直接相加作者记录的逐配料 kcal，十进制运算下与重建结果 **48/48 盘完全一致**。以下热量表的参考值来自这两种等价算法。它不提供实物量热仪测量值。[官方菜品 CSV](../data/raw/nutrition5k/metadata/dish_metadata_cafe2.csv) · [逐盘来源重算与对照](../runs/nutrition5k_cafe2_native_meal_v1/official_energy_field_audit.json)

- **DPF-Nutrition** 使用 Food2K 骨干和公开的完整多输出 checkpoint。模型从 RGB 预测相对深度，在 CPU 上读取克数和 kcal 原始输出。独立复跑直接使用作者图结构、RGB 变换、深度变换和发布权重，48 张上的质量、热量、脂肪、碳水、蛋白质五个输出全部逐值相同。发布者注明按 Nutrition5k 官方划分训练并提供 iOS CalBro 的 Core ML 实现。这次复跑使用公开 PyTorch 权重及预测深度。[模型卡和权重](https://huggingface.co/T0MYYY/dpf-nutrition/tree/05850dd44c18c12e2af4bfd7ff17e570164ea098) · [第一次预测锁](../runs/nutrition5k_cafe2_native_meal_v1/dpf_lock.json) · [作者变换独立复跑](../runs/nutrition5k_cafe2_native_meal_v1/author_dpf_replay.json)
- **FoodLMM** 在原 Q2 自由生成序列中按作者 `total_mass_head` 和 `total_calorie_head` 读取整餐输出。同一项只接受一个、为正且有限的总量标记。所有 48 个原始回答、生成长度和 151 个已编号质量标记均与首次逐配料复跑一致。整餐重量 27/48 有效，20 盘没生成总重标记，1 盘重复；整餐热量 44/48 有效，4 盘没生成总能量标记。26 盘同时给出两个有效总量。[公开模型原始头与生成规则](../runs/foodlmm_native_energy_v1/protocol.json) · [生成锁](../runs/foodlmm_native_energy_v1/prediction_lock.json) · [同图评分协议](../runs/nutrition5k_cafe2_native_meal_v1/protocol.json)

| 同图指标（每盘 MAE） | 盘数 | 训练中位数 | FoodCal 直接回归 | FoodCal 训练选中模型 | DPF-Nutrition | FoodLMM |
|---|---:|---:|---:|---:|---:|---:|
| 作者实称整餐克数，完整样本（g） | 48 | 90.08 | 38.85 | 47.57 | 36.68 | — |
| 作者实称整餐克数，三方都有克数（g） | 27 | 89.22 | 41.10 | 44.70 | **38.74** | 53.73 |
| 逐配料汇总热量，完整样本（kcal） | 48 | 154.96 | 116.13 | 112.31 | 107.39 | — |
| 逐配料汇总热量，三方都有热量（kcal） | 44 | 152.50 | 116.30 | 113.08 | 109.89 | **94.34** |

48 盘完整样本上，训练选中模型的克数 MAE 比训练中位数少 **42.51 g**（按时段配对重采样 95% 区间 24.71–60.00 g），热量 MAE 少 **42.64 kcal**（12.11–73.54 kcal）。相同 48 盘上，本地模型减 DPF 的克数差为 +10.90 g（−0.65 至 +22.45），热量差为 +4.93 kcal（−11.84 至 +21.99）。在 FoodLMM 返回唯一正值的同图子集上，本地模型减 FoodLMM 的克数差为 −9.03 g（27 盘，−26.08 至 +7.81），热量差为 +18.74 kcal（44 盘，−5.13 至 +44.69）。本地模型与这两个公开模型的配对误差差值区间均跨过零。[每盘输出、原始称重与能量来源](../runs/nutrition5k_cafe2_native_meal_v1/scored_rows.json) · [全部分母及配对区间](../runs/nutrition5k_cafe2_native_meal_v1/results.json)

在同一批 44 盘上，三种模型均有低估整餐热量的倾向，训练选中模型、DPF、FoodLMM 分别平均少估 88.25、74.30、69.07 kcal。这些数值评价直接报告整餐热量的能力，不能代替前文的菜名识别、克数关联及用户逐项确认。可用下列命令独立重算 1,873 行训练来源与选择准则、48 盘官方标签和来源热量、各方法覆盖及所有成对区间。[只读复核程序](../scripts/verify_cafe2_native_meal_energy.py)

```sh
.venv-sitting-posture/bin/python scripts/verify_cafe2_native_meal_energy.py check
```
