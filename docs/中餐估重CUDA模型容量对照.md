# RTX 4060 中餐估重模型容量对照

2026 年 12 月 9 日。在 RTX 4060 Laptop GPU 上用 CUDA 12.6 提取 DINOv2 特征并训练菜名识别头。Small 和 Base 的骨干分别有 22,056,576 和 86,580,480 个冻结参数，两套识别头分别训练 204,577 和 408,097 个参数。GPU 计算前向、反向和优化器更新。集合匹配沿用原实现的 CPU 匈牙利算法。项目虚拟环境的 CUDA 运行依赖从本机的独立目录载入。

沿用 418 餐训练、89 餐开发、69 餐校准的参与者隔离划分。识别使用相同的餐盘框、椭圆裁剪、菜目、阈值、训练采样和轮数。两种检索都在同一个训练参考库内，按整图特征比较相似度，每道菜取最多九位不同参与者的实称中位数。Base 特征只用于对应对照。每组训练种子为 26112615、26112616、26112617。另有历史 Small 椭圆结果作为参考，首个 CUDA 种子的计分与它一致。[三种子汇总](../runs/dfood_gpu_capacity_20261209/three_seed_summary.json) · [运行脚本](../scripts/study_dfood_gpu_capacity.py)

## DFood-TJ 结果

以下是三个种子的均值。克数指标计入漏菜与多报，分母为实称菜品数。热量误差用称重与同一菜谱能量密度计算参考值。

| 识别 / 克数检索 | 开发克差（g/份） | 校准克差（g/份） | 开发热量 MAE（kcal/餐） | 校准热量 MAE（kcal/餐） |
| --- | ---: | ---: | ---: | ---: |
| Small / Small | 68.82 | 69.92 | 187.52 | 214.39 |
| Base / Small | 63.98 | 66.86 | 180.22 | 190.69 |
| Small / Base | 69.04 | 69.23 | 187.17 | 213.44 |
| Base / Base | 64.21 | 66.37 | 180.66 | 193.95 |

Base 用于菜名识别时，平均漏菜减少。单独换 Base 的克数检索后，开发克差略升，校准克差略降。Base 识别配 Small 检索时，有两个种子同时通过两组的热量、含错漏克差和漏菜数要求。首个种子的校准克差从 66.97 升至 68.67 g/份。本轮未对 100 餐历史留出集重新评分。[种子 26112615](../runs/dfood_gpu_capacity_20261209/metrics.json) · [种子 26112616](../runs/dfood_gpu_capacity_20261209_seed26112616/metrics.json) · [种子 26112617](../runs/dfood_gpu_capacity_20261209_seed26112617/metrics.json)

## 公开商业应用餐照

用固定的种子 26112615 在 Li 等人 2024 年研究的 22 张公开补图上盲跑 Small / Small 和 Base / Small。图像由补件提取，保留同次拍摄画面。先锁定本地预测，再关联论文的热量参考及四款应用的历史结果。[原研究](https://doi.org/10.3390/nu16152573) · [同图复核](../runs/dfood_gpu_market_20261209/metrics.json)

Small 和 Base 分别在 22、21 张上产生了候选热量合计。两种本地模型和四款旧版应用共同有数值的 9 张上，Small 为 197.23，Base 为 242.75，Fastic 为 62.78，Foodvisor 为 75.58，HealthifyMe 为 111.40，MyFitnessPal 为 153.73 kcal/图。该本地合计直接使用全部自动候选，包含错认及漏报的影响。Base 把韩式拌饭中的食材报成多道 DFood 菜名，合计为 605.11 kcal，公开参考为 262.91 kcal。论文公开了应用热量，本组没有商业应用逐菜克数。

## 复跑

在项目根目录用同一虚拟环境 Python。对应 CUDA 版本的 Torch 和 torchvision 安装在 runs/dfood_gpu_cuda126_python312，进程内通过 PYTHONPATH 加载。Base 权重使用固定 Hugging Face 提交 f9e44c814b77203eaa57a6bdbbd535f21ede1415，运行脚本校验其文件。每次复跑选择新的输出目录。

```powershell
$env:PYTHONPATH = Join-Path $PWD.Path 'runs/dfood_gpu_cuda126_python312'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& '.\.venv-sitting-posture\Scripts\python.exe' -X utf8 scripts/study_dfood_gpu_capacity.py --seed 26112615 --output runs/dfood_gpu_capacity_replay
```

