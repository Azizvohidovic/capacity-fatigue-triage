# Capacity- and fatigue-aware human–AI triage for surface defect inspection

Code, model scores and full scenario results for the study

> A. V. Rashidov, *Capacity- and fatigue-aware human–AI triage for surface defect inspection* (manuscript in preparation, 2026).

A classifier scores every product. A three-way rule accepts products with a low score, rejects products with a high score and sends the rest to a human inspector. The study asks how the two thresholds should be chosen when the inspector can review only a limited share of output and becomes less accurate as the workload grows. Five policies are compared over 144 cost, capacity and fatigue scenarios on two public datasets, with paired bootstrap confidence intervals for every scenario.

![Pipeline](figures/F1_pipeline.png)

## Main results

| Dataset · classifier | Proposed rule better than a single threshold (95% CI above zero) | Worse (CI below zero) | Median saving |
|---|---|---|---|
| KolektorSDD2 · ResNet-18 | 59–66% of scenarios | 0% | 13–14% |
| KolektorSDD2 · EfficientNet-B0 | 78–81% | 0% | 11% |
| KolektorSDD2 · ConvNeXt-Tiny | 38–72% | 0% | 4–8% |
| Severstal (53% defective) · ResNet-18 | 92–100% | 0% | 13–14% |
| Severstal (10% defective) · ResNet-18 | 97% | 0% | 18–19% |

Ranges cover two rules for products the inspector cannot reach in time (reviewed at random and shipped; highest scores reviewed first). The inspector is simulated; see `code/phase2.py` for the sensitivity analyses (baseline accuracy, shape of the fatigue curve, asymmetric and difficulty-dependent errors, misspecified fatigue rate and capacity).

## Repository layout

```
code/
  prep.py                   KolektorSDD2: index + resized image cache
  sev_prep.py               Severstal: stratified 70/30 split + resized image cache
  train_cv.py               ResNet-18, k-fold cross-fitting -> scores_cv.json
  train_cv_backbone_colab.py  EfficientNet-B0 / ConvNeXt-Tiny with the same folds (GPU)
  analyze.py                Mondrian split-conformal thresholds
  phase1.py                 policies x overflow rules x calibration mode, all scenarios
  phase2.py                 inspector-model sensitivity and misspecification
  phase3.py                 paired bootstrap (2,000 resamples) for all 144 scenarios
  phase4.py                 capacity curves on test data; conformal validity
  summary1.py, fig_final.py summaries and figures
results/                    scores and scenario results (JSON) for every dataset and classifier
figures/                    figures used in the manuscript
```

`scores_cv.json` holds one record per image and split: `split` is `cal` (out-of-fold score, with its `fold`), `test_fold<k>` (score from fold model *k*) or `test` (mean of the fold models); `label` is 1 for a defective product; `p` is the score.

## Reproducing

```bash
pip install -r requirements.txt

# KolektorSDD2 (about 1.5 h on 2 CPU cores; minutes on a GPU)
mkdir ksdd2 && cd ksdd2
curl -LO https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip && mkdir raw && unzip -q KolektorSDD2.zip -d raw
cp -r ../code . && cp code/analyze.py .
python code/prep.py raw
python code/train_cv.py 10 5          # epochs, folds
python code/phase1.py && python code/phase2.py && python code/phase3.py && python code/phase4.py

# Severstal (labelled training set of the Kaggle competition, 12,568 images)
#   download the images to severstal/hf/data/... (e.g. from the Hugging Face mirror Voxel51/severstal_steel_defects)
#   and a labels.json with {"file", "label"} per image, then:
cd ../severstal && python ../code/sev_prep.py && python ../code/train_cv.py 6 3
SCORES=scores_cv.json PREV=0.1 python ../code/phase3.py   # PREV subsamples defectives to the given prevalence
```

Random seeds are fixed (fold split `random_state=42`, bootstrap seed 2026). Retraining on different hardware gives slightly different scores; the results in `results/` are the ones reported in the manuscript.

## Data and licences

- **KolektorSDD2**: J. Božič, D. Tabernik, D. Skočaj, "Mixed supervision for surface-defect detection: From weakly to fully supervised learning", *Computers in Industry* 129 (2021) 103459. Licence CC BY-NC-SA 4.0. The images are not redistributed here.
- **Severstal**: "Severstal: Steel Defect Detection", Kaggle competition (2019). Used under the competition's data terms for non-commercial research; the images are not redistributed here.

Code is released under the MIT licence. Model scores and results are derived from the datasets above and are shared for non-commercial research.
