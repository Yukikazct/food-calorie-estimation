# Food-R1 公开权重的已知配料估重

2026 年 11 月 26 日，复跑作者发布的 `zy12123/Food-R1` 固定版本 `c70e0d6585b1e81923432df46014d6ce32855e3f`。17.53 GB 的四个 BF16 分片逐个通过作者仓库的 LFS SHA-256 校验，推理使用原权重。PyTorch MPS 在单条验证中成功解析输出，耗时 1,156.2 秒。完整复跑使用本机 MLX-VLM、相同原版权重和冻结提示，图片输入处理的最长像素数上限为 262,144。两个后端的单条同图结果为 70 和 66 克，图片处理上限不同。[公开权重](https://huggingface.co/zy12123/Food-R1/tree/c70e0d6585b1e81923432df46014d6ce32855e3f) · [权重接收核验](../runs/food_r1_local_v1/official_weights.json) · [运行协议](../runs/food_r1_official_mlx_bf16_v1/protocol.json)

每次只给模型一张餐盘图和一个明确的菜名或配料名，沿用论文附录 Fig. S12 的回答格式。Nutrition5k 按冻结哈希从可用的官方 RGB 和深度测试交集抽 30 张，每个采集时段一张。每张图把实称最高的三种不同正重配料分成三个查询，名次和实称克数保留在独立答案表中。26 个所选时段也出现在本地训练或验证的宽时段分组，图片文件本身没有相同字节。作者公开代码建议读取 FoodDialogues 提取的照片，本次使用原始俯拍 PNG 的固定子集。[论文 §5.3、附录 C.2](https://arxiv.org/html/2606.04986v1#S5.SS3.SSSx4) · [样本清单与来源摘要](../runs/food_r1_referred_ingredients_v1/protocol.json)

| Nutrition5k 已知配料 | 每组份数 | Food-R1 本机 MAE（克） | 同图 Qwen3-VL-2B 4-bit MAE（克） | Food-R1 论文表 6（克） |
|---|---:|---:|---:|---:|
| 实称克数第 1 名 | 30 | 28.06 | 42.85 | 22.0 |
| 实称克数第 2 名 | 30 | 19.71 | 49.89 | 18.3 |
| 实称克数第 3 名 | 30 | 28.54 | 70.14 | 12.4 |
| 本机全部配料 | 90 | 25.43 | 54.29 | — |

全部 90 条回答可解析。Food-R1 比同图 Qwen3-VL-2B 逐份 MAE 低 28.86 克，按采集时段配对重采样的 95% 差值区间为 −36.78 至 −20.59 克。两模型的规模、训练数据与精度均不同。论文表 6 采用作者的样本，本机数值不能据此判断同一个样本上的复现偏差。[逐图输出](../runs/food_r1_official_mlx_bf16_v1/predictions.jsonl) · [独立计分](../runs/food_r1_official_mlx_bf16_v1/independent_score.json)

DFood-TJ 另按固定规则从已准入的复用开发集取 12 人、12 餐，使用既有椭圆盘面裁图排除盘外像素，50 个实称菜名分别查询。Food-R1 MAE 为 43.62 克，Qwen3-VL-2B 为 39.56 克。Food-R1 与同菜训练中位数在 48 个有足够同菜参考的相同目标上分别为 42.27 和 13.91 克。已冻结的菜单校正参考在重合的 30 项上为 11.92 克，Food-R1 为 36.40 克。本次复跑估计给定名称对应的重量，使用已看过的中餐开发组，不涉及自动逐菜识别或最终留出。[DFood 样本与参考](../runs/food_r1_referred_ingredients_v1/dfood_image_receipts.json) · [配对复算](../runs/food_r1_official_mlx_bf16_v1/independent_score.json)

在项目根目录用新输出路径复跑推理和计分。

```sh
.venv-sitting-posture/bin/python scripts/replay_referred_portion_prompt.py generate \
  --official --output runs/food_r1_official_mlx_recheck
.venv-sitting-posture/bin/python scripts/replay_referred_portion_prompt.py score \
  --output runs/food_r1_official_mlx_recheck
```
