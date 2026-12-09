# Dish Recognition and Portion-Based Energy Estimation from Meal Photographs

English IEEE conference-format course paper by Chentian Zou, School of Artificial Intelligence, Shandong University. [Read the paper](main.pdf).

## Experiments and supporting files

| Experiment | Evaluation | Records |
| --- | --- | --- |
| MobileNetV3-Small control | Three training policies and three seeds. Final-block tuning improves mean test accuracy by 0.36 percentage points over the frozen backbone on 2,500 Food-101 photos. | [Summary](../reports/food10_clean_v2/summary.json) |
| Unified DINOv2-Base classifier | One 180-class head trained on VIREO Food-172 and ten Food-101 classes, with two overlapping labels merged. Top-1 accuracy is 89.73% on 32,762 VIREO test photos and 98.12% on 2,499 Food-101 photos. An external six-dish cohort gives 195/210 correct. | [Training script](../scripts/train_unified_dishes.py) · [External evaluation script](../scripts/evaluate_unified_dish_external.py) · [Training record](../reports/course_submission/unified_protocol.json) · [Test results](../reports/course_submission/unified_results.json) · [External results](../reports/course_submission/unified_external210_results.json) |
| Computational cost | The deployed classifier has 86.72 million parameters and uses 23.16 billion MACs per photo. Local file-to-top-three inference averages 10.39 ms on the RTX 4060 Laptop GPU. | [Benchmark](../reports/course_submission/unified_benchmark.json) |
| Mixed-plate crop comparison | On 100 held-out meals, the Small-encoder ellipse arm reduces energy MAE from 257.61 to 226.40 kcal per meal. | [Paired results](../reports/dfood_public_20261129/metrics.json) |
| Three-seed mixed-plate ensemble | On 69 calibration meals the selected ensemble yields 179.57 kcal per meal and 62.74 g of inclusive mass error per weighed portion. Retrieved same-dish portions supply the mass estimates. | [Study](../docs/中餐三种子识别融合与估重复核.md) · [Local evaluation](../runs/dfood_gpu_ensemble_20261209_v2/metrics.json) |
| Ten referenced photos | Five mixed plates and five single-dish images give an energy MAE of 116.57 kcal per photo. The single-dish run used its ten-class DINOv2 classifier and standard servings. | [Sources and modes](../docs/五张中餐五张西餐热量实测.md) · [Per-image results](../reports/course_submission/ten_photo_results.csv) |

## Building the paper

The four numbered TeX parts concatenate to make [main.tex](main.tex). The repository includes the IEEEtran class, BibTeX style, bibliography and figures. From the paper directory, regenerate the combined source after editing a part.

```bash
cat part1.tex part2.tex part3.tex part4.tex > main.tex
tectonic main.tex
```

For PowerShell, the equivalent concatenation preserves the source bytes.

```powershell
$sourceBytes = foreach ($n in 1..4) { [System.IO.File]::ReadAllBytes((Resolve-Path "part$n.tex")) }
[System.IO.File]::WriteAllBytes((Join-Path $PWD "main.tex"), [byte[]]$sourceBytes)
tectonic main.tex
```

A traditional LaTeX build uses `pdflatex main`, `bibtex main`, and two more runs of `pdflatex main`. The underlying image, feature and weight files in `runs/` are local experiment artifacts.
