# IEEE Conference Paper

Source for the course report on ten-class food recognition and portion-based calorie ranges.

## Build

```bash
cd paper
cat part1.tex part2.tex part3.tex part4.tex > main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The result is `main.pdf` (9 pages after the synthetic mixed-plate probe added on 2026-11-17). The final build has no undefined references or overfull boxes. The class file `IEEEtran.cls` and bibliography style `IEEEtran.bst` are kept in this directory so the build does not depend on a system TeX Live installation of IEEEtran.

## Contents

- `part1.tex`: preamble, abstract, introduction, related work, dataset.
- `part2.tex`: method, network, optimization, calorie lookup, automatic multi-food extension, synthetic mixed-plate probe.
- `part3.tex`: experiments, results, deployed model, efficiency, calorie outputs, synthetic mixed-plate results.
- `part4.tex`: discussion, threats to validity, reproducibility, conclusion, bibliography.
- `references.bib`: cited works.
- `figures/`: copies of the result figures from `reports/food10/figures/` and `reports/build/`.

## Before Submission

The author name, department/affiliation and email in `part1.tex` remain placeholders because the actual details have not been supplied. Replace them before submission; do not infer an identity. All experimental numbers in the paper come from `reports/food10/results.csv`, `reports/food10/summary.json`, `reports/food10/deployment_benchmark.json`, the per-run files under `runs/`, and the mixed-plate artifacts under `runs/plate_multilabel_v1/`; they were not typed from memory.

The updated PDF describes the external pretrained Grounding DINO Tiny extension, per-region MobileNet checks, explicit disagreement review, multiple regions sharing one user-entered portion, and unestimated foods with partial calorie totals. Separate annotation review and local AP tools are described as infrastructure. Grounding DINO's arXiv metadata was checked against https://arxiv.org/abs/2303.05499; the model source and Apache-2.0 license are cited separately.

Development checks are documented in `docs/重叠食物处理.md`; they are not part of the nine classification experiments or the 91.00% whole-image test accuracy. The synthetic mixed-plate probe is documented in `docs/合成混盘多标签实验.md`; its plates are geometric composites, so its component F1 is not a canteen overlap or occlusion result. There is no new detector training, independent detection result, real-canteen cross-domain result, or occlusion-segmentation performance claim. Permitted real canteen photos and fully reviewed detection annotations remain necessary before those evaluations.
