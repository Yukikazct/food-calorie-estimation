# Dish Recognition and Portion-Based Energy Estimation from Meal Photographs

[Read the eight-page IEEE course paper](main.pdf) · [LaTeX source](main.tex) · [Application and demo](../README.md)

Chentian Zou, School of Artificial Intelligence, Shandong University. The December 13, 2026 revision compares the Apple Silicon refit with the original CUDA release. It also reports the energy ranges returned by the current web application.

## Results and evidence

| Study | Main result | Evidence |
| --- | --- | --- |
| MobileNetV3-Small controls | Over three seeds, tuning the final block improved mean ten-class accuracy by 0.36 percentage points. | [Nine runs](../reports/food10_clean_v2/results.csv) |
| Unified classifier on Apple M5 Pro | The 180-way head scored 89.74% on 32,762 VIREO photos and 98.12% on 2,499 Food-101 photos. | [Protocol](../reports/mac_20261213/unified_protocol.json) · [Selection](../reports/mac_20261213/unified_selection.json) · [Test results](../reports/mac_20261213/unified_test_metrics.json) |
| Cross-platform agreement | The two fits differed on 11 first choices out of 35,261 images. The earlier CUDA evaluation on 210 external photos yielded 195 correct. | [Original predictions](../reports/course_submission/evaluation_manifests/unified_test.csv) · [Changed rankings and macro-F1](../reports/mac_20261213/ranking_audit.json) · [External results](../reports/course_submission/unified_external210_results.json) |
| Warm single-dish inference | A local file to three candidates averaged 10.28 ms on MPS and 10.39 ms on CUDA. Both measurements exclude model loading and HTTP. | [MPS](../reports/mac_20261213/benchmark.json) · [CUDA](../reports/course_submission/unified_benchmark.json) |
| Historical crop comparison | With the Small encoder, the ellipse crop reduced energy MAE from 257.61 to 226.40 kcal per meal on 100 held-out meals. | [Paired results](../reports/dfood_public_20261129/metrics.json) |
| Mixed-plate refit | The three-seed ensemble yielded 179.57 kcal per meal and 62.74 g of inclusive error per portion on 69 calibration meals. | [Protocol](../reports/mac_20261213/mixed_protocol.json) · [Metrics](../reports/mac_20261213/mixed_metrics.json) |
| Ten-photo web evaluation | MAE was 116.57 kcal per photo. The reported ranges contained the references for two of five mixed plates and three of five single dishes. | [Inputs and references](../reports/course_submission/test_photos/README.md) · [Mac results](../reports/mac_20261213/ten_photo_web_results.json) |

## Reproduction

The two new figures use archived JSON files. Run the following from the repository root using the [project environment](../docs/课程实验与复现.md).

```bash
.venv-sitting-posture/bin/python scripts/plot_mac_validation.py
.venv-sitting-posture/bin/python scripts/plot_course_energy_ranges.py
```

The [Mac training notes](../docs/Mac本机训练与验证.md) describe the data and weights required for the following checks. The first uses the frozen head and cached features from a completed run, writing a new ranking audit. The second times a deployed MPS model on validation photos. The last requires the local web service on port 8780. Use fresh output paths.

```bash
.venv-sitting-posture/bin/python scripts/summarize_mac_unified.py runs/unified_mac_replay
.venv-sitting-posture/bin/python scripts/benchmark_local_unified.py --output runs/benchmark_replay.json
.venv-sitting-posture/bin/python scripts/evaluate_course_web.py --output runs/course_web_replay.json
```

## Build the paper

The four numbered TeX parts concatenate to form `main.tex`. The repository includes the IEEEtran class, BibTeX style, bibliography and figures. From `paper/` run

```bash
cat part1.tex part2.tex part3.tex part4.tex > main.tex
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

On PowerShell, preserve the bytes when combining the sources. Tectonic can also build the combined file.

```powershell
$sourceBytes = foreach ($n in 1..4) { [System.IO.File]::ReadAllBytes((Resolve-Path "part$n.tex")) }
[System.IO.File]::WriteAllBytes((Join-Path $PWD "main.tex"), [byte[]]$sourceBytes)
tectonic main.tex
```
