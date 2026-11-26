# Nutrition5k 跨餐厅与侧视单图估重

每次给一张真实餐盘 RGB 照片和一个配料名，让模型估计该配料的克数。Café 2 的 48 张俯拍覆盖 48 个采集时段，全部与项目此前用过的 Nutrition5k 俯拍和侧视时段分离。Café 1 的 15 张相机 A 侧视照片用来检验换机位后的表现。每图询问三项，每项独立提交，三项的官方重量排名、克数、深度和同盘其他菜名均不进入模型。图片来自 Google Nutrition5k，按 CC BY 4.0 使用。[作者项目页和采集说明](https://github.com/google-research-datasets/Nutrition5k) · [俯拍取样协议](../runs/nutrition5k_cafe2_external_v1/plan.json) · [侧视取样协议](../runs/nutrition5k_mixed_side_external_v1/plan.json)

Nutrition5k 的秤约以 ±1 g 精度记录每次向盘中加料的增量。一次加入的可以是一种配料，也可以是一道按已知食谱制作的成品；后一种按配方分摊到各配料。48 盘的 341 项正重量记录中有 81 项低于 1 g，8 项低于 0.01 g，最小为 0.001059 g。本文按原表计算误差，小数位数不能当作称量精度。[作者论文第 3.5 节](https://openaccess.thecvf.com/content/CVPR2021/papers/Thames_Nutrition5k_Towards_Automatic_Nutritional_Understanding_of_Generic_Food_CVPR_2021_paper.pdf#page=4) · [原表精度复核](../runs/ingredient_photo_portion_v1/unseen_sessions/four_way_score.json)

| 取样条件 | Café 2 俯拍 | Café 1 相机 A 侧视 |
|---|---:|---:|
| 有真值的选中照片 / 采集时段 | 48 / 48 | 15 / 15 |
| 与本地头的 1,873 张训练图和历史 30 图查询无时段交集 | 48 | 15 |
| 与项目历史 3,262 张俯拍及 29 张侧视均无时段交集 | 48 | 2 |
| 全部已知配料查询 | 144 | 45 |
| 本地 190 名词表内 / 词表外的查询 | 111 / 33 | 41 / 4 |

## 俯拍样本怎样独立于此前比较

作者公布 5,006 个扫描 ID。4,768 个 Café 1 扫描完整组成官方 RGB 训练集和测试集；Café 2 的 238 个扫描在这两个清单以外。沿用工程已有分组规则，把连续时间戳间隔不超过一小时的扫描并为一个采集时段。Café 2 共 58 个时段，与目前已核查的项目历史来源无交集。源数据未发布逐个实体盘的身份标记，时段边界是本地近似。用全部 238 个原始 ID 对既有实验、处理清单和文档逐字检索，没有发现其他逐图使用记录。外部预训练模型有无见过这些已公开照片，无法按图追溯。[官方扫描清单](../data/raw/nutrition5k/dish_ids/) · [独立重核](../runs/nutrition5k_cafe2_external_v1/independent_input_verification.json) · [历史逐图检索范围](../runs/nutrition5k_cafe2_external_v1/prior_local_use_search.json)

所有 Café 1 扫描最晚采于 2019 年 9 月 16 日，Café 2 最早始于 10 月 24 日，两者相隔 37.79 天。48 张俯拍分布在 30 个 UTC 日期，15 张侧视分布在 10 个日期。主分析按采集时段重采样，另按整天重新配对，检查同一天的菜单或拍摄条件相近会如何影响区间。[原始时间戳和逐日照片数](../runs/nutrition5k_cafe2_external_v1/calendar_dates.json)

238 个扫描中，10 个缺俯拍，另有 94 个未达到至少三种互异正重配料等条件。余下 134 个候选覆盖 48 个时段。每个时段按固定 SHA-256 顺序选图，先检查原始文件哈希、解码像素、全图差异哈希、固定中央区域差异哈希及彩色食物前景差异哈希。任一有效视图与旧图的汉明距离 ≤5 则排除。同时核对原始配料重量序列，凡新旧扫描间有相同的至少三项连续加料前缀，或本次不同时段间出现同一前缀，均不能同时入选。最终 48 个时段的第一候选全部通过。与 3,291 张旧图的最小全图、中央及前景距离分别为 10、11、13。对比原始发布对象清单，对全部候选逐文件校验 Google Cloud Storage MD5；另一路程序独立复核了全部入选照片的 MD5。[候选原图登记](../runs/nutrition5k_cafe2_external_v1/candidate_inventory.json) · [选中结果与筛查记录](../runs/nutrition5k_cafe2_external_v1/eligibility.json)

逐图看过冻结后的联系表，图片包括日照、器械阴影、盘边其他食物，也有盘面大幅出画的 `dish_1575997268`。这些拍摄条件均保留。每盘按官方配料克数选最大三项，平重按配料 ID 排列，再按独立哈希打乱提示顺序。9 条查询在菜品 CSV 中缺名称，由该行的配料 ID 查回官方配料名称。共 76 个不同名称，其中 23 个从未进入本地训练词表，涉及 33 次查询。覆盖率和所有模型的误差分母均需保留这部分。[48 盘照片联系表](../runs/nutrition5k_cafe2_external_v1/contact.jpg) · [作者配料词典](../data/raw/nutrition5k/metadata/ingredients_metadata.csv) · [预测输入](../runs/nutrition5k_cafe2_external_v1/queries.json)

## 侧视样本怎样选取

Café 1 的官方 RGB 测试 ID 中，197 个扫描所属的 19 个时段与本地头训练、历史 30 图对照分离。排除旧实验已预测过的单品扫描、配料不足或重名、分项之和与总重不合，以及有共同配料重量前缀的混盘后，69 个候选分属 16 个时段。只取作者相机 A 视频的第一帧，每个时段最多一图。一组候选缺失公开的相机 A 视频，最终 15 图。视频最初发布的 MD5 和提取 PNG 的全像素都经过另一路解码核对。[候选与排除数](../runs/nutrition5k_mixed_side_external_v1/plan.json) · [相机可用性](../runs/nutrition5k_mixed_side_external_v1/access_screen.json) · [原始视频对象](../runs/nutrition5k_mixed_side_external_v1/video_receipts.json) · [独立重核](../runs/nutrition5k_mixed_side_external_v1/independent_input_verification.json)

相机 A 首帧实际是斜俯视，画面中有餐盘边沿和标记，盛器也包括碗。两个队列来自不同餐厅、餐食和拍摄时间，侧视与俯拍的误差差异不能单独归因于机位。[15 张相机 A 首帧联系表](../runs/nutrition5k_mixed_side_external_v1/contact.jpg)

15 个混盘扫描及对应配料重量前缀均与已核查的旧研究样本分开，但其中 13 个采集时段此前出现在另一个单品研究。剩余 2 个完全新时段的 6 项查询单列，样本量只够描述这两餐。可在对应时段取得的两张官方俯拍相隔 24 秒，只有一项和两项正重配料，且构成同一次加料的前后序列，均未计入三项查询。[入选名单](../runs/nutrition5k_mixed_side_external_v1/photos.json) · [排除的俯拍记录](../runs/nutrition5k_mixed_side_external_v1/overhead_ineligible.json)

## 能追溯到哪些公开模型训练图

FoodLMM 作者代码直接从 `train_id.json` 抽取 Nutrition5k 扫描，并可按 ID 读取两家餐厅的标签。对照作者固定版本的实际清单，4,047 张全在 Café 1 官方训练内，较官方少 12 张；709 张测试清单与官方 RGB 测试完全一致。Café 2 的 48 个入选时段在作者训练、测试 ID、描述索引和对话文件中均未命中任何扫描。15 张相机 A 侧视的扫描 ID 则全部在作者测试清单，其中每一个宽时段都可在作者训练清单找到其他扫描。因而这组侧视与本地训练时段分离，但评估外部模型时需要说明其上游时段复用。[FoodLMM 训练取样代码](https://github.com/YuehaoYin/FoodLMM/blob/b1c52d8ea94ef19e4801dbb5a13673732bafce27/utils/nutrition5k_dataset.py#L245) · [作者 FoodDialogues 数据版本](https://huggingface.co/datasets/Yueha0/FoodDialogues/tree/ed22fa957e4ff1b0796471340cf3876579232304) · [逐文件身份和时段交集](../runs/nutrition5k_cafe2_external_v1/upstream_fooddialogues_membership.json)

Food-R1 发布的 CalorieBench-80K 还包含两份训练、一个推理链和一个测试 JSON。四个完整文件逐个核对作者的 Git/LFS 哈希后，均没有 Nutrition5k 原始扫描 ID；图片链接使用其他命名。作者训练脚本还引用独立的 Nutrition5k 专项训练 JSON，公开权重本身无法逐图追溯。前述可核查的 FoodDialogues 分割不足以排除重命名图或外部基础模型的预训练重叠。[Food-R1 数据路径配置](https://github.com/hustvl/Food-R1/blob/2d7f1e5a99b5c497768756f5b1010adc65d257e0/configs/foodr1.env.example#L35) · [CalorieBench 公开版本](https://huggingface.co/datasets/zy12123/CalorieBench-80K/tree/2648042514d650f819d558745c095d22e4b97e71) · [四份文件的逐项核查](../runs/nutrition5k_cafe2_external_v1/upstream_caloriebench_membership.json)

## 估重与热量的计分口径

本地模型从一张原始 RGB 图提取特征，对给定名称估重。它在两个队列各自的预测和同名训练中位数均已保存；词表外的结果保留为空。Café 2 另存仅含文件、图号和时段的照片表，供完全自动的菜名识别与份量估计独立使用。两种任务的输入差别影响结果解释。[俯拍本地预测锁](../runs/nutrition5k_cafe2_external_v1/local_lock.json) · [侧视本地预测锁](../runs/nutrition5k_mixed_side_external_v1/local_lock.json) · [无菜名照片表](../runs/nutrition5k_cafe2_external_v1/photos.json)

克数误差按每个目标与该配料记录的克数比较；同一张照片的三条查询在配对重采样时一同抽取。热量对照固定作者配料表的 kcal/g，只替换克数，因此每项绝对热量误差为该项目的绝对克数误差乘以来源密度。菜品 CSV 中部分能量字段为零，不能据此认定这盘餐零热量。三项配料可以只涵盖一餐中的一部分，统计单位始终为每个已知配料。[配料营养密度来源](../data/raw/nutrition5k/metadata/ingredients_metadata.csv) · [估重模型的训练与历史样本](Nutrition5k单图估重与独立池化复核.md)

## Café 2 的同图克数与热量结果

Café 1 的 48 个训练分组各提供一张图的三个折外目标，用 144 项训练结果选择统一的融合比例。候选公开模型占比为 0%、25%、50%、75%、100%，选中 **75% Food-R1 加 25% 本地模型**。每次再抽走一个训练组，用余下 47 组选占比，48 次仍均选 75%。外部 48 盘的 144 条 Food-R1 回答全部可解析。本地不支持其中 33 项，这些直接采用 Food-R1。先锁两种模型的逐项预测，再独立从 Café 2 原始菜品 CSV 与词典核对全部克数、配料排名、来源行和 kcal/g。[训练选择](../runs/nutrition5k_named_ensemble_v1/selection.json) · [真实预测锁](../runs/nutrition5k_cafe2_named_ensemble_v1/prediction_lock.json) · [独立计分](../runs/nutrition5k_cafe2_named_ensemble_v1/independent_named_score.json)

| 同图范围 | 方法 | 查询数 | 克数 MAE（g/项） | 重量导致的热量 MAE（kcal/项） |
|---|---|---:|---:|---:|
| 所有目标 | Food-R1 | 144 | 33.84 | 55.26 |
| 所有目标 | 固定融合，含 33 项回退 | 144 | **31.80** | **51.45** |
| 本地词表内 | 同名训练中位数 | 111 | 31.61 | 40.49 |
| 本地词表内 | 本地单图模型 | 111 | 29.15 | 39.88 |
| 本地词表内 | Food-R1 | 111 | 31.07 | 45.31 |
| 本地词表内 | 固定融合 | 111 | 28.42 | 40.37 |
| 本地词表外 | Food-R1，亦为融合回退值 | 33 | 43.16 | 88.74 |

按 48 个采集时段做 10,000 次配对重采样，融合减 Food-R1 的克数 MAE 差为 **−2.05 g**（95% 区间 −3.34 至 −0.78），热量 MAE 差为 **−3.81 kcal**（−6.14 至 −1.48）。把同一 UTC 日期的照片一起抽取，30 个日期给出的克数区间为 −3.33 至 −0.74 g。两者在整批上都有高估，融合平均高估 17.15 g，Food-R1 高估 19.93 g。在两种模型都支持的 111 项上，本地模型减 Food-R1 的克数差为 −1.92 g（−7.97 至 +3.84）；本地模型减同名中位数为 −2.45 g（−6.91 至 +1.89）。这两个区间均包含零。[逐项预测和称重](../runs/nutrition5k_cafe2_named_ensemble_v1/independent_named_score_rows.json) · [按日期重复比较](../runs/nutrition5k_cafe2_named_ensemble_v1/calendar_day_sensitivity.json)

| 记录重量排名 | 查询数 | Food-R1 MAE（g） | 固定融合 MAE（g） | 配对差的 95% 区间（g） |
|---|---:|---:|---:|---:|
| 第一重 | 48 | 43.63 | 41.27 | −5.11 至 +0.52 |
| 第二重 | 48 | 33.70 | 31.08 | −4.51 至 −0.85 |
| 第三重 | 48 | 24.20 | 23.04 | −3.54 至 +1.28 |

取冻结清单的第一张原图举例，同盘的黄瓜记录为 73.0 g，融合估 53.5 g；鸡肉记录为 61.5 g，估 123.2 g；小米记录为 15.4 g，估 11.9 g。鸡肉取作者密度 1.65 kcal/g，仅这一项的照片估重就使热量多算约 102 kcal。图中横线为训练校准区间。[来源原图](../data/raw/nutrition5k_cafe2_v1/imagery/realsense_overhead/dish_1572291695/rgb.png) · [同图三项估重与来源克数](../runs/nutrition5k_cafe2_named_ensemble_v1/first_frozen_plate.png)

## 训练目标为 80% 的单份估重区间

在打开外部称重前，为本地、Food-R1、融合三种估算分别冻结区间规则。用 144 条 Café 1 训练折外的 `|log((记录克数+1)/(估计克数+1))|` 残差，取排序第 116 个作为上下界在对数尺度的半径。融合计算某个训练组的残差时，用其他 47 组选融合占比。每个外部目标的克数下界至少为零；热量宽度是克数宽度乘该目标的官方 kcal/g。[预先冻结的区间规则](../runs/nutrition5k_named_ensemble_interval_v1/protocol.json) · [训练校准数值](../runs/nutrition5k_named_ensemble_interval_v1/calibration.json)

| 方法 | 来源克数落在区间内 | 跨餐厅实测覆盖率（时段重采样 95% 区间） | 平均克数区间宽度 | 固定来源后的平均热量区间宽度 |
|---|---:|---:|---:|---:|
| 本地单图模型 | 64/111 | 57.7%（48.7%–66.1%） | 70.87 g | 101.08 kcal |
| Food-R1 | 71/144 | 49.3%（39.6%–59.0%） | 83.83 g | 137.51 kcal |
| 固定融合 | 68/144 | 47.2%（37.5%–56.9%） | 71.81 g | 117.19 kcal |

融合在这批照片上降低了平均绝对误差，但训练时目标为 80% 的区间在新餐厅只覆盖约一半来源记录。网页若展示照片估重，需要保留用户调整克数的入口；该数据不能支持“80% 把握”的跨场景承诺。[完整覆盖率和分组误差](../runs/nutrition5k_cafe2_named_ensemble_v1/independent_named_score.json)

## Café 1 相机 A 的已知配料结果

侧视 15 盘的 45 项均取得可解析的 Food-R1 克数；其中本地模型支持 41 项，另外 4 项只使用 Food-R1。固定融合与 Food-R1 在相同 45 项上的克数 MAE 分别为 **29.48 和 31.47 g**，热量 MAE 为 **36.51 和 41.64 kcal**。融合减 Food-R1 的克数差为 −1.99 g（15 时段配对 95% 区间 −6.28 至 +2.25），热量差为 −5.13 kcal（−12.07 至 +0.53）。按 10 个 UTC 日期配对的克数区间为 −6.71 至 +2.62 g。这组数据容许融合改善或退步。[相机 A 已封存输出](../runs/nutrition5k_mixed_side_named_ensemble_v1/prediction_lock.json) · [独立评分和源记录](../runs/nutrition5k_mixed_side_named_ensemble_v1/independent_named_score.json) · [按日期核验](../runs/nutrition5k_mixed_side_named_ensemble_v1/calendar_day_sensitivity.json)

| 对照范围 | 查询数 | 同名中位数 MAE（g） | 本地单图 MAE（g） | Food-R1 MAE（g） | 固定融合 MAE（g） |
|---|---:|---:|---:|---:|---:|
| 本地词表内 | 41 | 35.76 | 37.55 | 32.44 | 30.26 |
| 本地词表外 | 4 | — | — | 21.50 | 21.50 |
| 项目旧研究没有使用过的两个时段 | 6 | 33.85 | 30.97 | 28.75 | 24.94 |

最后一行只有两餐，逐餐描述，不计算泛化置信区间。在全部 45 项上，Food-R1 训练目标 80% 的克数带实际覆盖 34 项（75.6%），融合覆盖 29 项（64.4%），平均带宽分别为 117.41 g 和 99.65 g。词表内 41 项中，本地单图效果弱于直接使用同名训练中位数。[逐项来源克数及估值](../runs/nutrition5k_mixed_side_named_ensemble_v1/independent_named_score_rows.json)

## 同一份餐换相机

补充实验在 Café 2 主结果和 Café 1 相机 A 结果已知后设计。固定沿用首批 48 个扫描、同一配料和同一训练权重，只更换输入相机。作者发布了其中 **34 盘**的相机 A 视频；另外 14 盘没有该相机文件，没有用其他相机补入。34 盘各取第一帧，共 102 个提示，逐字与原俯拍提示相同。80 个目标在本地词表内，22 个词表外。每一对都来自同一扫描及同一组配料克数记录，统计单位仍是 34 盘。[配对方案](../runs/nutrition5k_cafe2_paired_angle_v1/protocol.json) · [视频和输入锁](../runs/nutrition5k_cafe2_paired_angle_v1/input_lock.json)

俯拍分辨率均为 640 × 480，相机 A 均为 1920 × 1080。所有 34 源视频核对 Google MD5 后提取，另用独立下载并核对哈希的 FFmpeg 7.1 解码首帧，34/34 与 OpenCV 提取的推理 PNG 全像素相同。从并排图看，相机 A 普遍取景更近、色彩偏黄绿，盘面照明和器械阴影也变了。这组结果衡量真实相机通道变化，无法单独分离几何角度的作用。[34 组原图并排](../runs/nutrition5k_cafe2_paired_angle_v1/paired_contact.jpg) · [逐帧独立解码核验](../runs/nutrition5k_cafe2_paired_angle_v1/independent_decode.json)

| 摄像对照 | 每视图的配对项数 | 俯拍 MAE（g） | 相机 A MAE（g） | A 减俯拍的 95% 配对差（g） | 同一份两次估值平均相差（g） |
|---|---:|---:|---:|---:|---:|
| FoodCal 本地模型，词表内 | 80 | 26.75 | 25.49 | −1.26（−4.88 至 +2.72） | 11.91 |
| Food-R1，全部目标 | 102 | 32.79 | 41.23 | +8.44（+4.15 至 +12.85） | 19.60 |
| 固定融合，全部目标 | 102 | 30.06 | 37.00 | **+6.93（+3.03 至 +10.92）** | 17.12 |

同一组 102 份配料上，固定融合的重量致热量 MAE 从俯拍的 49.02 kcal/项升至相机 A 的 59.60 kcal/项，差为 +10.58 kcal（34 个配对时段 95% 区间 +2.30 至 +18.43）。固定融合的训练校准区间在这两种视图分别覆盖 50/102 与 44/102。两张图的估值会不同，即使照片里是同一份实物；34 个配对扫描均属于原 48 盘，仅用于比较这两种相机通道。[两视图逐盘估重与来源克数](../runs/nutrition5k_cafe2_paired_angle_v1/paired_rows.json) · [克数、热量和区间配对统计](../runs/nutrition5k_cafe2_paired_angle_v1/paired_results.json)

在项目根目录用已有数据复核两组照片身份、推理输入和已知配料的误差。

```sh
.venv-sitting-posture/bin/python scripts/verify_nutrition5k_external_inputs.py cafe2
.venv-sitting-posture/bin/python scripts/verify_nutrition5k_external_inputs.py side
.venv-sitting-posture/bin/python scripts/verify_cafe2_portion_results.py named
.venv-sitting-posture/bin/python scripts/verify_cafe2_portion_results.py angles
```

## 16 种已选食材在新时段的前瞻核验

先冻结规则，再筛去上述已使用的 48 个时段。余下 10 个时段有 21 次扫描，其中 2 次没有作者发布的俯拍，17 次有图但没有网页支持的食材记录。剩余 2 张都来自同一时段，按原有 SHA-256 顺序选一张，食材为意面。查遍原有项目输出未发现这 21 个扫描 ID 的逐图使用记录。对照项目中的 72,347 个图像路径，去除硬链接重复及 4 个实际为空、HTML 或 PDF 的同后缀文件，逐个检查了 57,788 个可解码文件。所选图对既有素材的全图、中央和食物前景最短差异哈希距离分别为 9、13、14，高于预置的 5 位排除界限。外部模型未公开的预训练素材仍无法逐图查验。[事先冻结的取样规则](../runs/ingredient_photo_portion_v1/unseen_sessions/protocol.json) · [21 次扫描的去向](../runs/ingredient_photo_portion_v1/unseen_sessions/candidate_inventory.json) · [图像及重复检查收据](../runs/ingredient_photo_portion_v1/unseen_sessions/input_lock.json)

四种估计先分别封存，然后读取作者原表。扫描 `dish_1575923893` 的意面记录为 **115.00 g**。表中百分比为估计减参考再除以参考；热量误差统一乘作者对该配料使用的 1.316 kcal/g。照片与菜名均未包含参考重量。[原始俯拍照片](../data/raw/nutrition5k_independent_named_session_v1/imagery/realsense_overhead/dish_1575923893/rgb.png) · [四路逐值复核](../runs/ingredient_photo_portion_v1/unseen_sessions/four_way_score.json)

| 已知同一食材名的方法 | 估计（g） | 克数差（g） | 相对误差 | 重量导致的热量绝对误差（kcal） |
|---|---:|---:|---:|---:|
| 网页第一次照片估重 | 34.57 | −80.43 | −69.94% | 105.84 |
| 网页相似餐盘与视觉回归估重 | 30.76 | −84.24 | −73.25% | 110.86 |
| 第一食堂 24 份意面记录的中位数 | 50.15 | −64.85 | −56.39% | 85.35 |
| 已发布 Food-R1 | 200.00 | +85.00 | +73.91% | 111.86 |

作者记录中意面为 **151.34 kcal**。网页对应 USDA 的无盐熟意面是 158 kcal/100 g，代入同样的 115 g 得到 **181.70 kcal**。换算相差 30.36 kcal，仅由所选能量密度不同造成。这个时段只提供一份记录；保留这次明显估偏的结果，不从它推断这些方法在意面或其他人群中的排序。[USDA 条目 168928](https://fdc.nal.usda.gov/food-details/168928/nutrients) · [网页和训练中位锁](../runs/ingredient_photo_portion_v1/unseen_sessions/baseline_lock.json) · [相似餐盘预测锁](../runs/confirmed_ingredient_retrieval_v1/new_sessions_lock.json) · [Food-R1 预测锁](../runs/ingredient_photo_portion_v1/unseen_sessions/food_r1/lock.json)
