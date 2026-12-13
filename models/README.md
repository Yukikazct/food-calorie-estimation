# 模型

`pretrained/mobilenet_v3_small-047dcff4.pth`是torchvision官方ImageNet初始化权重，来源与完整SHA-256在旁边的provenance.json中。torchvision源码采用BSD-3-Clause许可。

实际完成10类Food-101训练后，验证选定的模型才可部署为`food10/best.pt`。ImageNet权重不包含本项目训练过的10类分类头。

`grounding-dino-tiny/`是独立的本地自动定位模型：[IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny)，Apache-2.0。用指定虚拟环境运行 `scripts/download_food_detector.py` 获取固定版本和哈希校验的safetensors。其公开预训练权重未在本项目检测框上微调；不能把它的自动框选作为Food-101分类实验的训练结果。全部权重与来源清单保留在本机，复现时由下载脚本重建。

## 中餐与重量扩展

网页的中西餐单菜模型从 `dinov2-base/` 加载骨干。安装了 `unified-dishes-local/selection.json` 时，网页核验并使用本机复训的分类头、类别顺序、训练协议和验证记录。未安装时使用仓库发布的 `unified-dishes/`。发布版分类头 SHA-256 为 `3ddfd6346f88f220e24a7a6d94df123c268743243c80d601f6fcab9b19d8289b`。缺少统一模型时，具备相应权重的安装仍可使用课程十类和 `vireofood172/head.safetensors`。[发布版选模记录](../reports/course_submission/unified_selection.json) · [评估](../docs/VIREO中餐172类识别实验.md)

新克隆可从 [DINOv2-Base 固定版本](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415) 下载 `config.json` 和 `model.safetensors`，放进 `models/dinov2-base/`。骨干约 346 MB，运行时检查 SHA-256。仓库附带 180 类和 172 类小型分类头，启动 180 类单菜识别所需的本地骨干准备好后即可运行。

中餐混盘使用独立的 DFood-TJ 权重和训练组称重参考库。Mac 可通过 MPS 或 CPU 在进程内运行，需保留 `runs/dfood_local_base_v1/`、`runs/dfood_energy_public_676/`、`data/processed/dfood_energy_public_676/menu.json`、DINOv2 Base 与 Small、Grounding DINO Tiny。本机复训模型与原 CUDA 模型使用相同的三种子方案。[Mac 资产与复训](../docs/Mac本机训练与验证.md) · [原 CUDA 复跑](../docs/中餐三种子识别融合与估重复核.md)

`dpf-nutrition/` 和 `depth-anything-v2-small/` 供 DPF-Nutrition 整餐估重使用。准备脚本固定网络结构、365 MB 回归权重和相对深度模型的版本，首次推理再次校验 SHA-256。DPF 权重许可为 CC BY-NC 4.0，商用需另行授权。[公开权重](https://huggingface.co/T0MYYY/dpf-nutrition/tree/05850dd44c18c12e2af4bfd7ff17e570164ea098) · [实测范围](../docs/现成估重模型实测.md)

`chinese-food-resnet50/`保存固定版本的公开ChineseFoodNet 114类权重，使用`scripts/download_chinese_food_model.py`重建；该模型不是本项目重新训练，来源与哈希见`docs/中餐模型来源.md`。

`food_mass/best.pt`是本项目用Nutrition5k真实克数训练的整餐重量回归模型，来源、训练命令与评估见`docs/重量模型验证.md`，部署记录为同目录`provenance.json`。它不输出每个区域的克数，也不能代替称重。

`food_components/best.pt`是用真实配料组克数训练的整图19组重量份额头，绑定上述固定总重checkpoint。当前只提供研究预估，已观察到中餐食材误判，不能视作114道中餐的逐菜重量模型；不自动填写菜品克数。训练、独立测试和失败记录见`docs/食物组重量研究验证.md`。

## 本机开放识别与逐菜重量模型

`chinese-vlm-qwen3-2b/`为固定版本的Qwen3-VL-2B四位量化MLX模型，文件约1.8GB；使用`scripts/download_chinese_vlm.py`取得并校验。`fpb-food-weight/`为已审查FPB YOLOv12-S权重转换得到的safetensors；运行时仅载入张量与固定本机图，不执行外部pickle。两者为外部预训练能力，不能记为本项目训练成果。逐菜重量仍为研究估计，不能保证中餐泛化。固定来源、许可、复跑误差与使用边界见[开放菜品与逐菜重量](../docs/开放菜品与逐菜重量.md)。
