# 课程答辩与实验结果

[答辩 PPT](校园食堂菜品识别与热量估算答辩.pptx)包含约四分钟讲解备注。演示截图来自本机网页。逐菜估重的预测与代入实称份量的计算均由网页显示。

[英文 IEEE 论文](../../paper/main.pdf)记录训练、控制实验及结果，LaTeX 源在 [paper](../../paper/)。

| 评估 | 结果文件 |
| --- | --- |
| 180 类单菜统一识别，VIREO 与课程 Food-101 留出测试 | [总体指标](unified_results.json) · [训练协议](unified_protocol.json) · [验证选模](unified_selection.json) |
| 公开的另一来源中餐照片，6 道菜、210 张 | [同图比较](unified_external210_results.json) |
| 180 类模型参数量、MACs 与 RTX 4060 Laptop GPU 耗时 | [实测记录](unified_benchmark.json) |
| 本机网页的五张西餐照片和麻婆豆腐示例 | [逐图前三候选](unified_web_smoke.json) |
| 中餐混盘与西餐单菜，各 5 张 | [逐图热量评估 CSV](ten_photo_results.csv) · [误差合计](ten_photo_results.json) |

十图热量评估预先指定两条处理路线。中餐使用 DFood-TJ 混盘的逐菜估重，西餐按课程十类识别和标准份量计算。另列的本机网页实测用于核对统一模型的菜名输出。DFood-TJ 的 69 餐结果属于校准组，论文另报告独立的 100 餐裁盘对照。

混盘显示的热量参考范围按同菜实称记录的最小和最大份量换算。所有已勾选的菜品各有九位不同训练参与者的参考记录时，才显示各菜范围相加的结果。网页同时给出原来的热量点估计。此范围描述参考样本的份量差异。

复跑用的数据、骨干和实验缓存见 [模型说明](../../models/README.md) 及 [实验说明](../../docs/VIREO中餐172类识别实验.md)。Git 仓库提供可编辑 PPT、论文、结果摘要及小型分类头。
