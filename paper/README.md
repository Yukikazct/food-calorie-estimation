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

The current `main.pdf` is eight pages. Edit the four `part*.tex` files and regenerate `main.tex` before compiling. The repository includes `IEEEtran.cls` and `IEEEtran.bst` for consistent formatting.

## Contents

- `part1.tex`: preamble, abstract, introduction, related work, dataset.
- `part2.tex`: method, network, optimization, calorie lookup, automatic multi-food extension, synthetic mixed-plate probe.
- `part3.tex`: experiments, results, deployed model, efficiency, calorie outputs, synthetic mixed-plate results.
- `part4.tex`: discussion, threats to validity, reproducibility, conclusion, bibliography.
- `references.bib`: cited works.
- `figures/`: curves, controlled comparisons, confusion matrix and diagnostic examples for the second reviewed Food-101 split (`clean_v2`). The supporting results are in `reports/food10_clean_v2/`.

## Before Submission

Replace the author name, department or affiliation, email and PDF author metadata in `part1.tex` with the actual details before submission. The main results use `reports/food10_clean_v2/results.csv`, `summary.json` and `deployment_benchmark.json`, with underlying runs in `runs/food10_clean_v2/`. The validation-selected model scores 91.36% accuracy and 0.9133 macro-F1 on the 2,500 official test images.

The paper describes the external pretrained Grounding DINO Tiny extension, per-region MobileNet checks, explicit disagreement review, multiple regions sharing one user-entered portion, and partial totals when some foods cannot be estimated. It cites the model source and Apache-2.0 license.

Development checks for localization appear in `docs/重叠食物处理.md`. The synthetic mixed-plate probe in `docs/合成混盘多标签实验.md` and `runs/plate_multilabel_v1/` used the original manifest and checkpoint before the cross-split image audit. Its results describe geometric composites with potential same-source overlap. Canteen performance requires permitted real photographs and reviewed annotations.
