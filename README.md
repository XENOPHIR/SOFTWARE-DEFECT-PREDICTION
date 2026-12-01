# SOFTWARE-DEFECT-PREDICTION

End-to-end machine learning study: predicting which functions of a NASA flight-ground software system
contain defects, using static code metrics (McCabe and Halstead).

Individual project for the **Machine Learning** course, AZTU master's programme.

| | |
|---|---|
| **Author** | MURAD BABAYEV |
| **Group** | M636i |
| **Dataset** | NASA MDP **JM1** — PROMISE Software Engineering Repository; also OpenML dataset 1053 |
| **Task** | Binary classification: does a function have at least one reported defect? |
| **Twist** | Imbalance study (19.3 % defective functions in the raw file, 22.5 % after cleaning) |
| **Deadline** | 02.12.2026 |

---

## RESULT (TEST SET, USED ONCE)

| | PR-AUC (95 % interval) | ROC-AUC | Flagged | Recall | Precision |
|---|---|---|---|---|---|
| Dummy (defect rate) | 0.225 | 0.500 | – | – | – |
| McCabe rule `v(g) > 10` | 0.348 (0.309 – 0.394) | 0.634 | 18.3 % | 0.318 | 0.393 |
| **Final model: elastic-net logistic regression** | **0.417 (0.370 – 0.468)** | **0.698** | 17.2 % | 0.331 | 0.435 |

The final model flags the same share of functions as the McCabe rule (threshold 0.326, chosen on the
validation set). A second, high-recall threshold (0.144) finds 87 % of the defective functions but flags
69.5 % of all functions.

**Twist – imbalance study.** Class weights, random over-/undersampling and SMOTE (inside the CV folds) do not
improve the ranking of the logistic regression or the random forest; they only move the default operating
point and inflate the probabilities. For the logistic regression, class weights shift the intercept by
exactly ln 3.44 (the class ratio). Only the hinge-loss linear SVM needs rebalancing. The final model is
therefore trained without rebalancing and its threshold is chosen on the validation set under a review
budget.

Details and discussion: [report/REPORT.pdf](report/REPORT.pdf) (also as [Markdown](report/REPORT.md)).

## REPOSITORY STRUCTURE

```
data/        jm1.arff - original PROMISE file (with its header and acknowledgement note)
figures/     plots exported by the notebook (same names as in the report)
report/      REPORT.pdf / REPORT.md - written report (5-10 pages)
             numbers.json - every number of the report, written by the last notebook cell
             REPORT.template.md + build_report.py - report text; the numbers are filled in from numbers.json
SOFTWARE-DEFECT-PREDICTION.ipynb   full analysis A-G, runs top to bottom
```

## HOW TO RUN

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook SOFTWARE-DEFECT-PREDICTION.ipynb
```

Then run **Kernel → Restart & Run All** (about 5 minutes on two CPU cores; the hyperparameter search takes
most of it). The notebook reads `data/jm1.arff` from this repository, so no download is needed. All random
seeds are fixed (`RANDOM_STATE = 42`), so every number and figure in the report is reproduced by one full run (the only exception is the tuned
linear SVM, whose search can pick a different C on another machine; see Section 4 of the report).
The last cell writes `report/numbers.json`; after that

```bash
python report/build_report.py      # REPORT.md + REPORT.pdf from the template (PDF needs pandoc and Chrome)
```

rebuilds the report with exactly those numbers.

## DATA SOURCE AND ACKNOWLEDGEMENT

JM1 is a PROMISE data set made publicly available to encourage repeatable, verifiable and improvable
predictive models of software engineering. Creators: NASA Metrics Data Program; donor: Tim Menzies (2004).

- PROMISE repository: http://promise.site.uottawa.ca/SERepository
- OpenML: https://www.openml.org/d/1053
- Copy used here: `data/jm1.arff`, SHA-256 starts with `8ac4744e0807b491`
