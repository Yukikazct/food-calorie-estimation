# 菜品识别与热量区间估算

《神经网络与深度学习》课程第02题，中等难度。

课程材料见[英文 IEEE 论文](paper/main.pdf)、[最终九组实验与图表](reports/food10_clean_v2/)和[交付状态](docs/交付状态.md)。

**照片估重与热量。** 上传中餐单盘，在「餐盘逐菜研究预览」查看候选与实称份量参考。可以补漏、改名或展开一道漏菜追问。若已经知道照片里有什么食材，在「多菜同盘」选择对应的营养条目，16 种食材可按照片估克数，并用相似餐盘的同食材实称作第二次估计。两次建议均可修改；确认实际食用量后才计算热量。可用项目根目录的 `start_food_app.command` 启动当前版本。[中餐追问与验收](docs/一道漏菜追问与网页核对.md) · [16 种食材及同图误差](docs/16种已选食材的照片估重与热量.md)

**FPB 逐菜融合估重。** 在「开放菜品 · 本机模型」的多菜模式选择「FPB 菜单与逐菜融合估重」，再上传或重新识别餐照。每个框同时显示菜名、原版克数和融合克数，可选择同名营养条目、修改克数并确认。在 85 张 FPB 官方验证照片、255 份正实称菜上，将错报和漏报都计入，原版 S、网页融合与公开 M 的逐份克差分别为 183.29、165.86、166.15 克。这组照片以中亚菜品为主。[85 张验证照逐菜对照](docs/FPB全量逐菜同图复核.md) · [论文评分口径](docs/公开逐菜估重同图与论文口径.md) · [中餐混盘估重实验](docs/中餐逐菜重量改进实验.md)

在 FPB 官方发布的全部 2,196 张测试图上，按作者中心匹配规则，原权重复跑为 90.61 克（论文 90.95 克），网页融合估重为 82.28 克。两者严格匹配到的同一批 2,065 份菜上为 90.14 和 82.95 克。计入全部 2,660 份正实称的漏报与多报后，分别为 139.38、139.08 克/份。网页严格命中的份数较少，128 个文件超过网页像素上限；划分重合和额外的 413 张分层见复核报告。[官方测试复跑](docs/FPB官方测试全集网页复核.md) · [共同实称与分层](docs/FPB官方测试共同实称对照.md)

**与市售产品的同图比较。** 原研究公开的 22 张测试餐照上，默认开放网页给出 25 个菜名候选，能自动匹配克数并计算整餐能量的为 0/22。四款历史版本共有结果的 9 张上，每份热量平均绝对误差为 Fastic 62.8、Foodvisor 75.6、HealthifyMe 111.4、MyFitnessPal 153.7 千卡；项目离线整餐研究模型为 140.0 千卡。逐菜估重另与电子秤及公开权重比较。[商业原图、版本、覆盖和逐图分数](docs/22张公开餐照与商业应用同图对照.md)

当前网页新增**本机开放菜品识别与逐菜重量匹配**。模型文件齐备时默认进入“开放菜品 · 本机模型”，上传后自动给出多种食物名称与位置，不再限定为十类或114类。原114类中餐分支、Food-101十类课程模型和实验保留，可切换识别范围。

上传中餐单盘照片后，展开「餐盘逐菜研究预览」，点「查找菜名和参考克数」。可加入认对的菜、改正菜名、补漏菜，逐项确认食用量后计算热量。在预先指定的 98 顿中餐、376 份实称菜上，新模型自动命中 242 份、漏 134 份、多报 60 份，23 顿菜名完全正确。计入错漏后，平均每份克差 82.50 克；手机网页上改正误报和漏菜、输入四道菜的实称后，样例整餐为 752.3 千卡。[98 餐实称确认](docs/中餐混盘历史留出98餐确认.md) · [手机网页验收](runs/dfood_set_prediction_web_mobile_v1/verification.json)

在「多菜同盘」里，给菜品选择 DFood-TJ 营养条目后，42 种常见菜可点「按本餐照片查同菜份量」。网页显示相似餐盘中九位参与者对这道菜的实称中位数和范围。可以采用中位数或改填实际食用克数，逐项确认后计算热量。日记保存本次份量的依据。[网页验收与自动逐菜误差](docs/从餐盘照片到逐菜热量.md)

开放模式支持试用本机示例、填写漏掉的菜名和手动选择有来源的营养条目。2026-11-21 的两轮定位蒸馏、混盘菜名复核和网页验证见[混盘定位蒸馏与菜名复核](docs/混盘定位蒸馏与菜名复核.md)。

在开放模式里，FPB 回归模型只对菜名和位置都唯一匹配的区域显示“模型估计约 X 克”。核对实际菜品并选择同名、有来源的营养条目后，可以点「填入照片估计克数」，再逐项确认并合计热量。逐菜结果和日记会标记「照片模型估重」，也可改填实测克数。**FPB 以中亚菜为主，常见中餐的匹配覆盖率和估重精度仍有限。**缺营养来源或未核对份量的菜可以保留为未估算项。整餐和食材组模型仍在可选研究参考中。[逐菜重量与热量流程](docs/开放菜品与逐菜重量.md)

十类整图分类使用按验证集 Macro-F1 选定的 MobileNetV3-Small。按文件、解码像素和匹配图案复核后，排除了 6 张跨集合的同源训练图，包括一张裁切的华夫饼照片。新版训练 / 验证 / 官方测试为 5,994 / 1,500 / 2,500 张。当前网页使用种子 42 的末块微调模型，官方测试正确 2,284 张，Accuracy 91.36%，Macro-F1 0.9133。[实验结果](docs/实验结果.md)。另完成合成混盘多标签方法验证：800个1–3菜拼接盘上component F1为0.639、整盘exact为0.165，同批单标签基线折算F1约0.455；单菜top-1为91.12%。该盘面由单菜图几何拼接，**不是真实食堂重叠准确率**，详见[合成混盘多标签实验](docs/合成混盘多标签实验.md)。

开放分支使用Qwen3-VL本机模型生成菜名和框，不提供虚构的分类概率；114类分支仍由Grounding DINO定位，再提供局部Top-3。支持删除误检、补圈漏检、同份区域合并及本机标注导入导出。以上91.36%仅为当前十类整图分类结果，不能作为新增模型或多菜品检测准确率；现有真实上传检查属于功能验收。

可用摄像头拍照或上传照片。点选菜名后，可以按实称克数、半份或几份填写。混盘上的编号可直接打开对应菜品，有同名营养条目时会显示来源供选择。选用 DFood-TJ 白米饭后可对照 100、155、219 克三张实称照片，再按自己这份修改。已核对的餐食可按日期回看和复用。[同类产品流程与本机实测](docs/同类产品功能对照.md)

## 运行

双击 **`start_food_app.command`**，打开 **http://127.0.0.1:8780/**。

终端在项目根目录运行：

```bash
.venv-sitting-posture/bin/python scripts/start_food_app.py --open-browser
```

继续复用已安装的Python3.12.2/PyTorch2.8.0环境，因此虚拟环境目录保留原名称。实际业务代码与命令已改为`foodcal`。未训练时，网页明确提示模型未就绪；已核验营养条目的菜品可以手动选择并计算热量。

## 自动识别多种食物

新设备首次使用自动定位，先下载约690MB的公开模型（只下载权重，不上传图片）：

```bash
.venv-sitting-posture/bin/python scripts/download_food_detector.py
# 官方站点连接受限时可使用同版本镜像；下载仍逐文件校验上游哈希
.venv-sitting-posture/bin/python scripts/download_food_detector.py --endpoint https://hf-mirror.com
```

本机已完成下载。未安装定位模型时仍可切换“一种菜品”或手动圈选。定位模型在CPU运行，原菜品分类器继续使用MPS；首次上传会加载定位权重。

## 中餐与重量模型

**混盘可用同一台秤逐道称重。** 在「菜品与份量」中选好每道菜，点击「用一台秤逐道称重」。既可以逐道加到盘里，也可以从现成的混盘逐道取出。输入起始读数和每次操作后的读数，页面显示每道菜的差值；同一道分几次盛会相加。采用后再核对份量、合计热量。

**逐菜实称照片可导出研究记录。** 为当前照片的菜品保留电子秤读数，核对菜名、区域和份量后，可在「保存纠错记录与标注审核」下载包含图像哈希和原始读数的 JSON。[采集步骤](docs/逐菜实称照片采集.md)

**只知道整盘净重时也能核对逐菜克数。** 列齐所有菜，在「已知整盘净重」输入食物净重和已经单独称过的菜。未提前去皮时可填连盘总重和同一空盘重量，由网页计算净重。只缺一道时按差值计算。四道菜均可对上 DFood-TJ 实称菜品且重量处于适用范围时，可以参考网页为未称的菜分配的剩余重量。采用后须逐项核对，日记分别标记实称、差值和参考估计。[适用菜品、误差与称重条件](docs/已知餐盘净重的逐菜估算.md)

**按件数与包装净含量换算。** 称出几件同规格食物的净重，选「按实称件数换算」填写实际吃了几件。包装食品可录入标签上的千焦或千卡及对应克数，也可从本机日记选用已有标签。装有 macOS 命令行工具时，可以用「从包装照片读取标签」取得建议，核对后再采用。填写包装净含量后可按食用包数换算。日记保留原标签和份量依据。

**记录混盘实际吃下的重量。** 选「餐前减餐后」，逐道填写扣除餐具后的餐前和剩余重量。可将称量草稿留在本机，重开网页后继续。餐前和餐后相等时，这道菜记为未食用。手工输入或暂缓的其他菜品可一起核对。也可按营养条目选用最近一次实称份量作为本餐的可编辑参考。

**记录自己做的菜。** 在单菜或混盘展开「自制菜配方」，选有营养来源的食材，填写各自用量和整锅成品可食净重，再按本次食用克数或整锅等份计算。食材库增加 50 项常用的生熟食材、油脂和调味品，也可选录入过的包装营养标签。保存后的配方可在本机下次选用，日记保留当时的用量和成品净重。[食材与配方验收](docs/同类产品功能对照.md)

在「记录时间和餐别」可以补记过去的餐食，选择早餐、午餐、晚餐或加餐。已保存餐食的时间、餐别和食用克数可分别修改。

「饮食记录」可查看最近 7 天已保存餐食的热量区间，并通过 JSON 文件备份和恢复本地记录。

没有秤时，选定营养条目后可对照 **39 道中餐的 108 张实称照片**，包括米饭、杂粮饭、青菜、炒豆芽和清蒸肉丸。也能保存自己称过的单菜照片、净重与餐具描述，与当前照片或混盘中的菜品区域并排查看，再决定是否采用克数。个人照片存于当前浏览器。饮食记录会标明份量依据。[公开参考图册](foodcal/static/portion-photos/catalog.json) · [其中 30 道菜、81 张混合餐盘图例的网页核验](runs/dfood_reviewed_portion_guides_expanded_v1/browser/verification.json) · [份量功能验收](docs/现成估重模型实测.md)

重复吃相同餐食时，可以在饮食记录里选择「带入上次份量」，把上次克数作为可编辑参考。每道菜仍要重新确认，使用旧记录中的包装营养标签或当前可用的营养参考条目。

**俯拍整餐可直接使用公开的 DPF-Nutrition 权重。** 上传整盘照片，展开「估计整餐重量与查看食材组参考」，点「估计俯拍整餐 · DPF-Nutrition」。在 507 张 Nutrition5k 官方测试照片上，平均绝对误差为 30.56 克，同图课程模型为 46.21 克。在 482 张 DFood-TJ 中餐开发照片上，DPF 误差升至 106.02 克，网页的「分析这盘中餐」专用模型为 18.74 克。页面分别展示整餐总重与逐菜份量。[实测与使用范围](docs/现成估重模型实测.md)

```bash
# 新设备首次准备公开权重；当前演示机器已安装
.venv-sitting-posture/bin/python scripts/prepare_dpf_meal_model.py
.venv-sitting-posture/bin/python -m foodcal estimate-dpf --image data/raw/nutrition5k/imagery/realsense_overhead/dish_1556575327/rgb.png
```

中餐模型约95MB，固定版本及逐文件摘要校验；仅下载公开模型，图片不上传外部服务：

```bash
.venv-sitting-posture/bin/python scripts/download_chinese_food_model.py --endpoint https://hf-mirror.com
```

覆盖麻婆豆腐、宫保鸡丁、红烧肉、西红柿炒鸡蛋等114个原模型类别，不包含全部中餐。米饭等6个主食粗类别由定位器提供，不能与114类分类精度混为一谈。完整来源、重复标签处理及公开图片实推证据见[中餐模型来源](docs/中餐模型来源.md)。

重量模型使用Nutrition5k的3262张真实俯拍RGB和实测整盘克数，按官方划分派生2203训练、552验证、507测试。在本机训练冻结MobileNetV3特征与回归头，按验证集MAE选择；独立保留测试集MAE为46.21克、MAPE为39.31%，训练集典型重量常数基线的测试MAE为114.93克。误差只适用于该俯拍数据集，不能保证手机斜拍或中式餐盘具有相同表现；没有输出未经校准的置信区间。

```bash
# 下载约1.31GB的RGB和实测标签，不下载视频或深度图；已有完成清单须另选版本目录
.venv-sitting-posture/bin/python scripts/prepare_nutrition5k_mass.py
.venv-sitting-posture/bin/python scripts/verify_nutrition5k_mass.py --output data/processed/nutrition5k_mass_v1/verification_recheck.json
# 本机已有v1结果；复跑使用新的输出目录，保留原证据
.venv-sitting-posture/bin/python scripts/train_food_mass.py --output runs/food_mass_v2 --device mps
.venv-sitting-posture/bin/python scripts/evaluate_food_mass.py --run runs/food_mass_v2 --output runs/food_mass_v2/evaluation
.venv-sitting-posture/bin/python scripts/deploy_food_mass.py --run runs/food_mass_v2 --output models/food_mass_v2
```

当前部署为`models/food_mass/best.pt`。数据和许可见[重量数据来源](docs/重量数据来源.md)，训练与独立复核见[重量模型验证](docs/重量模型验证.md)。网页自动显示的是整餐总重，逐菜重量及其对应自动热量仍需要额外监督和验证，不能用总重按框面积分配来冒充模型。

另已实际训练19组整图配料重量模型，按实测配料克数学习份额，保留独立测试与重算证据。但公开中餐照片已出现明显食材误判，因此网页只提供标明局限的研究入口，默认中餐上传不自动生成这类估计，也不写入各菜份量或热量。详情与失败样例见[食物组重量研究验证](docs/食物组重量研究验证.md)；已核查的GitHub方案及真实逐份重量数据见[逐菜重量数据调研](docs/逐菜重量数据调研.md)。

## 类别

披萨、汉堡、薯条、热狗、炒饭、煎饺、寿司、冰淇淋、华夫饼、肉酱意大利面。英文类别和固定顺序在 [configs/default.json](configs/default.json)。

## 数据准备

数据源：[Food-101官方页面](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)。原图版权属于各自权利人，科学研究之外的使用按官方说明处理。

```bash
.venv-sitting-posture/bin/python scripts/download_food101.py --prepare
```

命令支持断点续传和单实例锁，校验官方压缩包 MD5 后只解压所选十类。验证集来自官方训练集，按种子 42 划分，按已核实的同源记录保留测试或验证侧。当前划分配置为 `configs/clean_v2.json`，跨集合同源清单为 `configs/food101_reviewed_pairs.csv`。

在新设备上，可先安装[uv](https://docs.astral.sh/uv/)并执行：

```bash
uv venv --python 3.12.2 .venv-sitting-posture
uv pip install --python .venv-sitting-posture/bin/python -e . 'torch==2.8.0' 'torchvision==0.23.0'
.venv-sitting-posture/bin/python scripts/download_pretrained.py
```

这会安装`pyproject.toml`中的项目依赖并校验官方初始化权重；`requirements-macos-py312.lock.txt`另记录本机完整复用环境，其中含新项目不需要的历史依赖。下载及训练脚本使用POSIX文件锁，当前验证平台为macOS。正式训练前，实验脚本还会用一张真实训练图片完成官方ImageNet模型的推理与资源检查。

进度记录：`runs/setup/food101_download.json`；当前清单：`data/processed/food101_10_clean_v2/manifest.csv`。下载任务已启动时不要再开第二个准备进程。

## 训练与对比

实验脚本顺序完成A/B/C三种设置，按验证集Macro-F1选模型，最后评估固定方案的官方测试集并部署。本机三种子实验已完成；新设备首次训练可使用：

```bash
.venv-sitting-posture/bin/python scripts/run_food_experiments.py --config configs/clean_v2.json --output runs/food10_v2_rerun42 --device mps
```

上面的复跑写入独立目录，保存三个条件的预测和选模记录。以下种子 43/44 的旧脚本和历史结果属于早期划分。同一输出有单实例锁；完整实验可跳过，未完成的训练不会伪装成可续训权重，重试需选择新的`--output`。`--wait-for-data`仅用于等待已启动的下载任务。不要同时运行下面的单组命令；它们用于单独复现实验。

本机seed42是加入`--no-deploy`接口前保存的原始协议，已完成的结果予以保留。当前脚本与旧协议哈希不一致时会拒绝直接重用旧输出目录；独立重跑应使用新的`--output`。已有部署模型时可加`--no-deploy`，完成评估并保留当前部署。

按预先计划复跑种子43、44（数据划分固定为种子42，只更改训练随机种子）：

```bash
.venv-sitting-posture/bin/python scripts/repeat_food_experiments.py
```

该脚本依赖本机已完成的seed42实验，默认使用MPS。顺序输出`runs/food10_seed43/`、`runs/food10_seed44/`，总状态`runs/food10_repeats/status.json`。复跑不覆盖已选定的网页模型。全部完成后汇总：

```bash
.venv-sitting-posture/bin/python scripts/benchmark_food_classifier.py --device mps
.venv-sitting-posture/bin/python scripts/summarize_food_results.py
.venv-sitting-posture/bin/python scripts/verify_food_results.py
```

```bash
# A：冻结预训练骨干，仅训练分类头
.venv-sitting-posture/bin/python -m foodcal train \
  --output runs/frozen_seed42 --mode frozen --device mps

# B：在相同数据与设置下，解冻最后一个特征块
.venv-sitting-posture/bin/python -m foodcal train \
  --output runs/last_block_seed42 --mode last_block --device mps

# C：在B的设置上加入颜色增强
.venv-sitting-posture/bin/python -m foodcal train \
  --output runs/last_block_aug_seed42 --mode last_block --augment --device mps
```

训练只按validation选择最佳权重；最终test留到方案固定后评估。每轮输出使用新目录，记录实际曲线、验证指标、模型与配置。对比A/B检验微调范围，对比B/C检验增强。

```bash
.venv-sitting-posture/bin/python -m foodcal evaluate \
  --checkpoint runs/last_block_seed42/checkpoint.pt \
  --output runs/last_block_seed42_test --split test --device mps
```

顺序实验脚本将选定的10类checkpoint部署到`models/food10/best.pt`。替换已加载的分类、中餐或重量模型后须重新启动服务；启动器通过代码、配置及模型摘要拒绝复用不匹配的旧进程。也可启动时用`--checkpoint`指定其他已训练十类模型。ImageNet1000类初始化模型不能代替菜品分类器。

## 营养估算

中餐菜单可手选 587 个有营养来源的参考条目，支持简繁体、关键词和类别查找。100 个条目有来源直接发布的单位重量，另有 18 个点心可按个或条折算。三个虾饺约 94 克，若实际食用了 75 克，手动输入后按香港食物安全中心原表得到 120 千卡。已有电子秤读数时可扣去餐具或餐后剩余重量，再采用净克数。

上传只含一只盘或碗的照片，在“中餐单盘份量参考”查看整盘克数和盘中菜名。DFood-TJ 留出 334 张的整盘平均绝对误差为 35.93 克。另一个拍摄场景中，267 张仅 174 张定位到单盘，误差为 159.82 克。“点心与地方菜”提供 52 个候选，最新版在独立留出集的 49 张菜单内照片上有 39 张前三命中。[跨场景估重与中餐菜单复核](docs/跨场景估重与中餐菜单复核.md)

营养条目的具体食物描述、单位和来源保存在`data/nutrition.json`，说明见[营养数据来源](docs/营养数据来源.md)。原十类按`kcal/100g × 用户输入克数/100`计算；参考范围描述已列配方的差异，不是置信区间，也不能覆盖任意油量和做法。逐菜模型估计与整餐研究估计分别保留来源，均不能当作称量真值，也不自动核准新增菜品的营养值。

## 检查

```bash
.venv-sitting-posture/bin/python -m foodcal check
.venv-sitting-posture/bin/python -m unittest discover -s tests -v
.venv-sitting-posture/bin/python data/nutrition_sources/verify_sources.py
node scripts/check_food_browser.mjs
```

浏览器图片识别验收可指定本机真实图片，例如`FOOD_TEST_IMAGE=data/raw/food-101/images/pizza/1001116.jpg FOOD_BROWSER_OUTPUT=runs/setup/browser_trained node scripts/check_food_browser.mjs`。截图只作为流程验证；正式准确率来自完整的2500张官方测试图。

项目计划与课程对应见 [项目计划](docs/项目计划.md)，实际运行记录见[运行记录](docs/运行记录.md)。原始课程要求Word仅保留在本机，仓库提供相关要求摘录。代码仓库：[Yukikazct/food-calorie-estimation](https://github.com/Yukikazct/food-calorie-estimation)，保留原有Git提交历史。原始图片、虚拟环境、模型权重和本机训练输出通过下载与训练脚本在本地重建。
