# LeFood-Set 固定机位白饭单图估重

用 LeFood-Set 作者表中的 78 个白饭餐前记录，测试在固定相机、白灰盘和近似一致构图下，普通 RGB 照片的米饭面积能否比同菜中位数更好地预测作者表列克数。每次只使用同一记录的一张餐前照片。参考文件中的餐后照片、克数及观察者分级均不进入模型或评分。匹配的餐前标签为 72 至 237 克，源文档未明确每条记录的空盘扣皮步骤。[论文](https://doi.org/10.1371/journal.pone.0320426) · [官方数据](https://doi.org/10.17632/cchsk79jkt.1) · [来源核验](独立逐菜实称数据核验.md)

## 轮廓与分组

在中央盘内用中性灰环带估计 LAB 黄度和局部亮度纹理的背景，再通过黄色种子和纹理筛查取一个连通区。提取图像归一化面积、宽高及边缘粗糙度。所有 78 张都返回轮廓。按固定哈希抽取 12 张无重量标注的叠图，轮廓均圈住主要饭堆，个别把近邻的阴影边缘或零散米粒包含在内。作者未提供真掩码，因此覆盖率衡量是否返回候选。[盲看叠图](../runs/lefood_rgb_rice_area_v1/blind_mask_audit.png)

78 餐均属相同的文件名前缀。按连续匿名餐号每 15 号成组，共 11 组。逐组留出时，同时从拟合中排除相邻两个组，避免过近的采集序号出现在训练与留出。模型惩罚与面积或形状方案均只由各次内层训练分组选择。前后照片同属一条物理记录。源数据缺少参与者映射，不能将这些匿名号段解释为已证实的人员隔离。[冻结协议](../runs/lefood_rgb_rice_area_v1_receipt_recheck/protocol.json)

## 同一批 78 张餐前图的结果

| 方法 | 逐餐 MAE（克） | 餐号块等权 MAE（克） | 绝对误差 P90（克） |
| --- | ---: | ---: | ---: |
| 训练同菜中位数 | 25.12 | 27.32 | 46.75 |
| 面积校正 | 24.83 | 26.99 | 48.67 |
| 面积与轮廓形状校正 | 25.23 | 27.24 | 46.34 |
| 内层训练选择的视觉方法 | 24.91 | 27.07 | 48.67 |

内层选择面积方案的留出图占 71 张。最终按次选择的方案比基线逐餐少 0.20 克、按餐号块等权少 0.25 克。按餐号块重采样的等权改善 95% 区间为 −0.50 至 1.04 克，绝对误差 P90 多 1.92 克，未达到两种 MAE 均改善 5% 的门槛。该批仅覆盖受控拍摄的印尼白饭，网页份量流程维持现有选择与确认方式。[结果](../runs/lefood_rgb_rice_area_v1_receipt_recheck/result.json) · [逐餐预测](../runs/lefood_rgb_rice_area_v1_receipt_recheck/predictions.json) · [分组与指标独立复算](../runs/lefood_rgb_rice_area_v1_receipt_recheck/independent_verification.json)

首次冻结后，源审计文件的说明文字更新触发了协议摘要校验。评分在新目录运行，照片与克数记录、代码及分割特征与原冻结记录逐字节一致。

```sh
.venv-sitting-posture/bin/python scripts/study_lefood_rgb_rice_area.py plan \
  --output runs/lefood_rgb_rice_area_replay
.venv-sitting-posture/bin/python scripts/study_lefood_rgb_rice_area.py extract \
  --output runs/lefood_rgb_rice_area_replay
.venv-sitting-posture/bin/python scripts/study_lefood_rgb_rice_area.py evaluate \
  --output runs/lefood_rgb_rice_area_replay
```
