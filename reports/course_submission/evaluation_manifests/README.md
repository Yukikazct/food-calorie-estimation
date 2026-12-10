# 正式评估样本清单

下列 CSV 从已冻结的逐图预测导出。每行的 `archive_path` 对应原数据包中的图片，`sha256` 对应本项目实际读取的文件。全部 **35,640 张**照片逐一通过文件哈希核对。原始数据包按各自的来源取得，供网页演示的十张图片另存于 [test_photos](../test_photos/)。

| 文件 | 用途 | 逐图内容与结果 |
| --- | --- | --- |
| [unified_test.csv](unified_test.csv) | 180 类单菜模型的留出测试 | VIREO Food-172 的 32,762 张中，Top-1 命中 29,397 张，Top-3 命中 31,796 张。Food-101 课程十类的 2,499 张中，分别命中 2,452 和 2,490 张。 |
| [external_210.csv](external_210.csv) | 独立来源的六道中餐 | 从发布者的测试名单按菜名映射与去重规则保留 210 张，统一模型 Top-1 命中 195 张，Top-3 命中 206 张。 |
| [mixed_calibration_69.csv](mixed_calibration_69.csv) | 已部署混盘方案的校准组 | 69 餐，使用三组 DINOv2-Base 分类头的平均分，报菜阈值 0.45。记录各菜实称与估计克数、菜谱参考热量及预测热量。整餐平均绝对误差为 179.57 千卡。 |
| [crop_study_holdout_100.csv](crop_study_holdout_100.csv) | DINOv2-Small 混盘裁剪对照的独立留出组 | 100 餐。同一图片分别采用全图和餐盘椭圆裁剪，整餐热量平均绝对误差分别为 257.61 和 226.40 千卡。 |

### 如何定位图片

- **VIREO Food-172** 使用本项目实际下载的飞桨镜像归档路径 `splitedDataset/…`。镜像中的 `train/eval` 文件夹名仅表示图片的存储位置。课程训练单独恢复研究者划分并去重，本清单中每行都属于最终测试组。[实际图像包](https://aistudio.baidu.com/datasetdetail/124758) · [研究划分](https://github.com/Daniel23589/LLM-MTFR/tree/c56a8b32e11ec47b515c8e68dae3001158ce91b7/food_datasets/VireoFood-172/annotations)
- **Food-101** 使用官方归档中的 `food-101/images/类名/文件名.jpg`，评价名单限课程十类。[Food-101 数据集及下载](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)
- **外部中餐** 的 `archive_path` 指向 Kaggle 数据集第 1 版中的 `images/…`，`dish_zh` 给出测试类名。[16 Famous Chinese Dishes](https://www.kaggle.com/datasets/patzer0/16-famous-chinese-dishes)
- **DFood-TJ V3** 的图片位于公开照片归档的 `DFoodTJ-F-Nutr/img/`。餐号含前导零，用电子表格打开时可将 `photo_id` 列设为文本。参考热量按该餐各菜的实称克数乘相应菜谱热量密度后求和。[原始称重餐照及菜谱](https://doi.org/10.57760/sciencedb.28012)

### 如何复核指标

在两张单菜表中，`truth` 是目标类别，`top1`、`top2`、`top3` 是同一次预测的前三名。统计 `truth == top1` 的行数可得首选命中数，统计前三列包含 `truth` 的行数可得前三命中数。两个测试域均使用全部 180 个输出类别。标签合并与样本划分见 [训练协议](../unified_protocol.json)，类别 ID 见 [统一词表](../../../models/unified-dishes/class_ids.json) 与 [VIREO 中英文菜名](../../../foodcal/vireo_labels.json)。[留出结果](../unified_results.json) · [外部结果](../unified_external210_results.json)

在 69 餐表中，对 `abs_error_kcal` 列取平均值即可复算整餐误差。这一批餐用于复核在开发组选择的方案。100 餐表对应单独的裁剪实验，可分别计算 `full_image_kcal`、`plate_ellipse_kcal` 相对 `reference_kcal` 的绝对误差均值。[三模型混盘方案](../../../docs/中餐三种子识别融合与估重复核.md) · [裁剪对照结果](../../dfood_public_20261129/metrics.json)
