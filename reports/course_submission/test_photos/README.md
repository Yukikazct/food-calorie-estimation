# 课程十图测试集

本目录收录答辩所用的 5 张中餐混盘和 5 张西餐单菜，图片字节与课程评测一致。网页演示可从下列两个目录选图。按编号记录菜名、克数和热量后，再与参考答案比对。

| 图片 | 网页操作 | 份量依据 |
| --- | --- | --- |
| [中餐 CN01–CN05](中餐/) | 选择「中餐混盘估重」，上传一张餐盘照片。复现自动候选的评测时勾选全部候选。 | 模型从训练图库检索同菜的实称份量。 |
| [西餐 WE01–WE05](西餐/) | 选择「菜品识别」，上传单菜照片。复现标准份量评测时采用首选菜名。 | 单份重量取自评测预先指定的 USDA 规格。 |

## 盲测输入与计分

[推理清单](inference_inputs.json)仅含样本编号、菜系和相对于本目录的图片路径。菜系用于指定识别模式。模型输出封存后，按样本编号和图片 SHA-256 关联[参考答案](references.json)。参考答案逐项记录图像尺寸、菜名、参考热量、份量依据和来源。五张西餐原始对照实验使用课程十类模型，当前网页 180 类模型对这些图片的预测见[单菜实测记录](../unified_web_smoke.json)。

本目录保留中餐盲测、西餐盲测及西餐对照模型的逐图预测和对应的 `.lock.json` 文件。从仓库根目录在项目 Python 环境中运行以下命令，可验证封存文件与图片哈希，并将复算结果另存到 `runs/course_test10_recheck/`。该步骤只需 Python 标准库。

```bash
python scripts/score_course_mixed_photos.py reports/course_submission/test_photos --output-dir runs/course_test10_recheck
```

按原评测协议，十图热量平均绝对误差为 116.57 千卡/图。[逐图结果 CSV](../ten_photo_results.csv) · [分组结果 JSON](../ten_photo_results.json)

## 复测当前网页

启动项目网页后，从仓库根目录运行以下命令。脚本逐张请求本机 8780 端口，中餐勾选全部自动候选，西餐直接采用统一 180 类模型的首选菜名和该类预设份量。全部预测结束后才读取参考答案。报告逐图记录点估计、参考区间与区间是否包含参考热量。缺少估计或区间的样本保留在报告内，区间覆盖率以全部输入为分母。[网页复测结果](../ten_photo_web_results.json)

```bash
python scripts/evaluate_course_web.py --output runs/course_test10_recheck/web_results.json
```

## 图片来源与使用条件

| 编号 | 图片及热量来源 | 图片使用条件与处理 |
| --- | --- | --- |
| CN01–CN05 | DFood-TJ V3 发布的餐照和逐菜实称记录。参考热量由实称克数与对应菜谱的每百克热量换算。 | 原始 PNG，CC0 1.0。[数据集](https://doi.org/10.57760/sciencedb.28012) |
| WE01 | Nutrition5k 官方测试集的披萨俯拍图，原餐次为 `dish_1560203400`。整盘重量与热量取自同一编号的元数据。 | Nutrition5k，Thames 等，CC BY 4.0。保留官方俯拍 PNG。[数据集](https://github.com/google-research-datasets/Nutrition5k) · [许可](https://creativecommons.org/licenses/by/4.0/) |
| WE02、WE03 | Xinyi Li 等，*Nutrients* 2024。汉堡和肉酱意面的份量取自补充表 S2，能量取自正文表 10。 | 原论文 CC BY 4.0。两张照片分别裁自补充图 S1B 的 B12、B21 图格。[论文与补充材料](https://doi.org/10.3390/nu16152573) · [许可](https://creativecommons.org/licenses/by/4.0/) |
| WE04 | Wendy’s UK 中份薯条官方商品图，菜单标准份为 98 克、176 千卡。 | 图片权利归原权利人。产品页未标明通用再分发授权。课程样本按透明边界裁切，居中补白。[官方产品页](https://www.wendys.com/en-gb/menu-items/medium-fries) |
| WE05 | 澳大利亚麦当劳原味甜筒官方商品图，菜单标准份为 89 克、139 千卡。 | 图片权利归原权利人。产品页未标明通用再分发授权。课程样本按透明边界裁切，居中补白。[官方产品页](https://www.mcdonalds.com/au/en-au/menu/desserts/soft-serve-cone.html) |

五张中餐来自五位参与者的新餐次，均未进入混盘训练。上述参与者曾出现在开发组或校准组。西餐的汉堡和肉酱意面也曾用于已发表的商业应用同图对照。两张品牌图引用官方标准份营养值，画面中实物的重量未单独称量。
