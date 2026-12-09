# VIREO Food-172 中餐单菜识别实验

在 RTX 4060 Laptop GPU 上，以冻结的 DINOv2-Base 为特征提取器，使用 VIREO Food-172 图像训练 172 类线性分类头。测试目标是从整张照片识别一道中餐的菜名。克数和千卡不属于本次训练标签。[训练协议](../runs/vireofood172_dinobase_20261209/protocol.json)

## 图像与训练方法

图像来自飞桨项目《基于 ResNet-152 模型的 172 种食物图像分类》关联的数据包，共 110,241 张 224 × 224 JPEG。文章用 ResNet-152 分阶段训练，按作者重分的 8∶2 队列报告 82.684% 正确率。本实验按类号和原始文件名恢复研究者发布的训练、验证及测试名单，因此后文的增幅只使用本项目在相同照片上的实测结果。[参考文章](https://aistudio.baidu.com/projectdetail/3395323) · [原图包](https://aistudio.baidu.com/datasetdetail/124758) · [研究划分](https://github.com/Daniel23589/LLM-MTFR/tree/c56a8b32e11ec47b515c8e68dae3001158ce91b7/food_datasets/VireoFood-172/annotations)

原名单中有 863 组像素相同的图像跨越不同集合。除完全相同的图像外，本实验还筛查压缩、水印等造成的小幅变化，用 64 位差值哈希的汉明距离不超过 3、16 × 16 RGB 缩略图的平均通道差不超过 2/255 判定近重复。同组有冲突标签时整组剔除，其余按测试、验证、训练的优先顺序保留一张。去重后训练、验证、测试分别为 **62,897、10,742、32,762 张**，每组都有 172 类。大幅裁剪或视角变化的同源图仍有可能通过筛查。[解码与像素核验](../data/raw/vireofood172/decode_audit.json) · [近重复剔除清单](../runs/vireofood172_dinobase_20261209/exact_duplicates.json)

对每张图提取 768 维 CLS 特征并作 L2 归一化，以交叉熵和 AdamW 拟合分类头。分类头训练 60 轮，学习率 0.002，权重衰减 0.01，批量 256。按验证集 Top-1 选中第 57 轮，当时验证正确率为 90.02%。锁定权重后再评价测试集。[训练程序](../scripts/train_vireofood172.py) · [选模记录](../runs/vireofood172_dinobase_20261209/selection.json)

## 留出测试与 ResNet-50 基线的比较

| 测试照片 | 模型 | 首选正确率 | 前三命中率 |
|---|---|---:|---:|
| 全部 172 类，32,762 张 | 本次 DINOv2-Base 分类头 | 89.84% | 97.09% |
| 38 个共有类，8,894 张 | 网页中餐 ResNet-50，输出 114 类 | 61.24% | 77.54% |
| 相同的 8,894 张 | 本次分类头，输出 172 类 | 88.90% | 96.71% |

在全部 172 类上，首选命中 29,434 张，前三命中 31,808 张，宏平均 F1 为 0.8991。共有类比较只纳入两个词表中名称可以一对一对应的菜品。两个模型均在各自完整词表中预测。对同一批照片，有 2,690 张由原模型答错、本次模型答对，也有 230 张方向相反，净增加 2,460 张正确预测。外部 ResNet-50 的原始训练照片无法逐张比对，这项比较衡量两个模型在 VIREO 测试照片上的实际差异。[总体指标](../reports/course_submission/vireo172_results.json) · [逐类指标](../runs/vireofood172_dinobase_20261209/per_class_test.json) · [同图预测](../runs/vireofood172_dinobase_20261209/paired_predictions.json)

## 换一批中餐照片后的表现

另取 *16 Famous Chinese Dishes* 发布者划入 test 的照片。根据两套模型的菜名表，预先确定六个可明确对应的菜品。215 张候选照片逐张与 VIREO 全部 110,241 张及本批照片进行感知去重，保留 210 张。两个模型都使用整图、按各自完整的类别表作答。[外部图像来源](https://www.kaggle.com/datasets/patzer0/16-famous-chinese-dishes) · [事先固定的映射与筛选规则](../runs/vireo172_external_course/protocol.json) · [实测清单与剔除记录](../runs/vireo172_external_course/cohort.json)

| 菜品 | 照片数 | 网页 ResNet-50 首选正确 | VIREO 分类头首选正确 |
|---|---:|---:|---:|
| 宫保鸡丁 | 33 | 27 | 32 |
| 水煮鱼片 | 28 | 18 | 21 |
| 糖醋里脊 | 37 | 32 | 33 |
| 酸菜鱼 | 34 | 28 | 34 |
| 鱼香肉丝 | 43 | 35 | 42 |
| 麻婆豆腐 | 35 | 34 | 33 |
| **合计** | **210** | **174（82.86%）** | **195（92.86%）** |

在这六类外部照片上，首选正确率提高 **10.00 个百分点**，前三命中率从 93.33% 提高到 98.10%。有 28 张仅本次模型首选正确，另有 7 张仅原模型首选正确。样本来自公开网络图片，结果的适用范围仍局限于这六个菜品和这批照片。[逐图结果](../runs/vireo172_external_course/predictions.json) · [汇总](../reports/course_submission/vireo172_external210_results.json)

## 网页示例与份量

麻婆豆腐在 172 类测试中有 292 张，首选正确 267 张，召回率 91.44%。其余 25 张中有 14 张被认作红烧豆腐。网页的麻婆豆腐示例也出现了这一对混淆。172 类分类头把红烧豆腐排第一、麻婆豆腐排第二，ResNet-50 基线首选正确。该照片未用于选择模型。[逐图预测](../runs/vireofood172_dinobase_20261209/test_predictions.json) · [示例推理](../reports/course_submission/vireo172_demo.json)

混盘入口的 825 克和 1,328.90 千卡来自六道误报菜品的份量累加。网页现在先比较上传照片与 DFood-TJ 实称餐盘图库的图像特征。相似度下限取自训练图库，按每张照片排除同一参与者后最近邻相似度的第 1 百分位确定。这张单菜照片低于下限，网页提示转单菜识别。通过检查的照片仍须勾选实际存在的菜品才显示合计。这项检查属于输入适用性筛查，仍可能放过域外照片。[网页处理](../foodcal/mixed_plate.py) · [浏览器回归](../scripts/check_combined_food_browser.mjs)

在项目根目录执行以下命令，使用保存的权重对本地图片给出前三个候选。路径可换成自己的照片。

```powershell
.\.venv-sitting-posture\Scripts\python.exe -X utf8 scripts/predict_vireofood172.py foodcal/static/meal-example.jpg
```

## 网页使用的中西餐统一模型

网页的默认单菜入口只运行一次 DINOv2-Base 编码，将归一化的 768 维 CLS 特征送入一个 180 类线性分类头。训练图包含 VIREO 的 62,897 张和 Food-101 课程十类的 5,989 张。十类中煎饺、肉酱意面与 VIREO 共用标签，另增八类，包括披萨、汉堡、薯条和冰淇淋。课程中的普通炒饭与扬州炒饭、菠萝炒饭分别保留。选择“仅中餐”或“仅课程十类”时，使用相同权重，只限定输出范围。[类别表](../models/unified-dishes/class_ids.json) · [训练与选模协议](../reports/course_submission/unified_protocol.json)

按两个验证集首选正确率的等权平均选择分类头，选中课程样本损失权重 2.0、第 58 轮。随后锁定权重，在完整的 180 个类别内预测。VIREO 测试集首选正确 **29,397/32,762（89.73%）**，前三命中 **97.05%**；课程十类测试集首选正确 **2,452/2,499（98.12%）**，前三命中 **99.64%**。预先知道类别范围、分别使用专用模型时，两套测试集的首选正确率为 89.84% 和 99.16%。在同一批 210 张外部中餐照片上，统一模型首选正确 195 张。[留出测试](../reports/course_submission/unified_results.json) · [外部同图评估](../reports/course_submission/unified_external210_results.json)

将项目的五张西餐测试图逐张提交给网页，披萨、汉堡、肉酱意面、薯条、冰淇淋均排第一。网页麻婆豆腐示例首选红烧豆腐，麻婆豆腐排第二。混盘识别与估重继续使用 DFood-TJ 的餐盘模型。[网页接口六张实测照片与结果](../reports/course_submission/unified_web_smoke.json)
