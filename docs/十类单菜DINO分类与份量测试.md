# 十类单菜 DINOv2 实验

使用 Windows 笔记本的 RTX 4060，在相同的 Food-101 十类 clean_v2 划分上比较已有 Windows MobileNetV3-Small 和新的 DINOv2 Base。训练 5,994 张，验证 1,500 张，官方测试 2,500 张。对同一项目清单的原始文件和转正后的像素分别做哈希核查，未发现跨划分的相同图片。DINOv2 作者曾用 Food-101 训练图检索预训练语料，并报告了评估基准的近重复清理，本项目无法独立逐图核验上游语料。[DINOv2 论文附录](https://arxiv.org/html/2304.07193#A1)

沿用原图像变换，取 224 像素中心裁剪。冻结 DINOv2 的 86,580,480 个参数，拼接全图 CLS 和局部 token 的均值，得到 1,536 维向量。逐维中心和标准差仅用训练图计算。用 CUDA 训练一个含 15,370 个参数的十分类线性头，固定 25 个 epoch、AdamW 学习率 0.001、种子 42。预先约定验证准确率和 Macro-F1 均高于原模型才采用新头。冻结选择后评估一次官方测试。[实验协议](../runs/course_food10_dino_20261209/protocol.json) · [选择记录](../runs/course_food10_dino_20261209/selection.json)

| 单菜分类指标 | Windows MobileNetV3-Small | DINOv2 Base 线性头 |
|---|---:|---:|
| 验证 Top-1 | 87.40% | 98.07% |
| 验证 Macro-F1 | 0.87405 | 0.98065 |
| 官方测试 Top-1 | 91.48% | 99.16% |
| 官方测试 Macro-F1 | 0.91466 | 0.99161 |

新模型 Top-3 命中 2,498/2,500 张。与同图旧模型比较，198 张由错转对，6 张由对转错。汉堡的 F1 最低，为 0.97813。以上均衡量已选十类的菜名识别。配方、实际份量及混盘漏菜会另外影响热量误差。[官方测试逐图预测](../runs/course_food10_dino_20261209/test_predictions.csv) · [各类指标](../runs/course_food10_dino_20261209/test_metrics.json)

## 本机网页和复跑

本机的 `models/food10/best.pt` 已包含完整骨干、线性头、标准化参数和标签。项目根目录运行下列命令打开网页。默认 Python 环境在 CPU 上也可以载入此文件。

```powershell
& '.\.venv-sitting-posture\Scripts\python.exe' -X utf8 scripts/start_food_app.py --open-browser
```

通过正常 HTTP 上传既有测试图 pizza/1001116，新版 Top-3 是披萨、冰淇淋、华夫饼；选择披萨并确认 150 克后，网页显示 351.0–430.5 千卡。该区间反映项目所列参考配方的差异。[网页验证记录](../runs/course_food10_dino_20261209/web_smoke.json)

下面的命令在新目录从实际图像复跑，并将选出的模型导出为网页可读取的文件。已有输出不会被覆盖。运行需要本地 Food-101、DINOv2 Base 原始权重、Windows MobileNet 对照和已有的 CUDA 运行库目录。

```powershell
$env:PYTHONPATH = (Resolve-Path 'runs/dfood_gpu_cuda126_python312').Path + [IO.Path]::PathSeparator + $PWD.Path
$py = '.\.venv-sitting-posture\Scripts\python.exe'
& $py -X utf8 scripts/study_food10_dino_probe.py --output runs/course_food10_dino_replay
& $py -X utf8 scripts/study_food10_dino_probe.py --output runs/course_food10_dino_replay --export-checkpoint runs/course_food10_dino_replay/web.pt
```

外部单菜照片的批量入口是 `scripts/predict_course_single_dish.py --images 图1.jpg 图2.jpg --output 新文件.json`。它只从图片预测菜名，再对 Top-1 启用预先固定的 USDA 家庭量具或件数。例如汉堡按一只、薯条按一份中号、披萨按一片中号薄底计算。用该克数和项目菜品的每百克区间计算上下限，评分点取区间中点。每张记录保留采用的份量和食物成分表出处。照片中的真实克数可能与这份参考相差很大；网页正式记录使用用户确认的克数。[份量规则](../scripts/predict_course_single_dish.py) · [USDA 单份资料](../data/nutrition_sources/usda_portions.json)
