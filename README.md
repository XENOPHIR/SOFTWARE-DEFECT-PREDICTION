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
| **Twist** | Imbalance study (19 % defective modules) |
| **Deadline** | 02.12.2026 |

---

## REPOSITORY STRUCTURE

```
data/        jm1.arff - original PROMISE file (with its header and acknowledgement note)
figures/     plots exported by the notebook
report/      written report (PDF)
SOFTWARE-DEFECT-PREDICTION.ipynb   full analysis, runs top to bottom
```

## HOW TO RUN

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook SOFTWARE-DEFECT-PREDICTION.ipynb
```

Then run **Kernel → Restart & Run All**. The notebook reads `data/jm1.arff` from this repository,
so no download is needed. All random seeds are fixed (`RANDOM_STATE = 42`), so every number and figure
in the report is reproduced by one full run.

## DATA SOURCE AND ACKNOWLEDGEMENT

JM1 is a PROMISE data set made publicly available to encourage repeatable, verifiable and improvable
predictive models of software engineering. Creators: NASA Metrics Data Program; donor: Tim Menzies (2004).

- PROMISE repository: http://promise.site.uottawa.ca/SERepository
- OpenML: https://www.openml.org/d/1053
- Copy used here: `data/jm1.arff`, SHA-256 starts with `8ac4744e0807b491`
