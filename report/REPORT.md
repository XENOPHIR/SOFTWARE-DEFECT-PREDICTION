# Software Defect Prediction on NASA JM1, with an Imbalance Study

<div class="meta">

**Murad Babayev** · group M636i · Machine Learning, AZTU master's programme · December 2026  
Code and data: <https://github.com/XENOPHIR/SOFTWARE-DEFECT-PREDICTION> – the notebook
`SOFTWARE-DEFECT-PREDICTION.ipynb` reproduces every number and figure of this report (fixed seed 42; for the tuned linear SVM see Section 4).

</div>

<div class="abstract">

**Abstract.** Static code metrics of 8,911 C functions from NASA's JM1 project are used to predict
which functions have a reported defect (22.5 % do). Seven model families (eight models) are compared on
the same folds and tuned with the same budget. The chosen model, an elastic-net logistic regression on log-transformed
metrics, reaches a test PR-AUC of 0.417 (95 % interval 0.370 – 0.468), against 0.348
for the classic McCabe rule `v(g) > 10`. The twist studies the class imbalance. Class weights, random over-
and undersampling and SMOTE do not improve the ranking of models that estimate probabilities; they only move
the default operating point and inflate the probabilities – for the logistic regression exactly by an
intercept shift of ln 3.44. Only the hinge-loss SVM needs rebalancing to work at all. The operating point is
therefore set with the threshold on validation data, under an explicit review budget.

</div>

## 1 Problem

Review and test time is limited. A model that ranks functions by their risk of containing a defect lets a team
look at the riskiest code first. The task is binary classification: from the static metrics of a C function,
predict whether at least one defect was reported for it. The two errors have different costs. A missed
defective function (false negative) lets the defect reach integration or operation, where it costs much more
to fix; a false alarm costs one unnecessary review. But a detector that flags almost everything is useless,
because it saves no effort.

The primary metric is therefore **PR-AUC** (average precision) of the defective class: it is independent of a
threshold and concentrates on the minority class, which ROC-AUC does not (Saito and Rehmsmeier, 2015).
ROC-AUC is reported as well, and at the chosen operating threshold recall, precision and **F2** (recall
weighted twice as much as precision). Accuracy is not used: always answering "clean" already gives 81 % on
the raw data.

## 2 Data and preparation

**Data.** JM1 comes from a real-time ground system written in C and was published by the NASA Metrics Data
Program in the PROMISE repository (Sayyad Shirabad and Menzies, 2005; OpenML data set 1053). Each of the
10,885 rows is one function with 21 metrics: McCabe's cyclomatic, essential and design complexity
(McCabe, 1976), Halstead's measures and their operator/operand counts (Halstead, 1977), and line counts.

**Quality and cleaning.** The NASA data sets have known quality problems (Shepperd et al., 2013; Petrić et
al., 2016), and JM1 shows them: 1,973 rows (18 %) are exact copies of other rows, 88 metric vectors occur
with both labels, 5 rows have missing values, and – after removing the copies – 972 functions with code have
a Halstead length of zero, i.e. their Halstead values were not measured. Three rules were fixed before any label was looked at: (R1) drop exact
duplicates – otherwise a function and its copy can sit in the training and the test set at once; (R2) drop
one corrupted row with fractional counts; (R3) set the unmeasured Halstead values to missing and add a flag
`halstead_missing`. Conflicting labels, small Halstead counting differences and very large functions were
kept on purpose: they are real. After cleaning, **8,911 functions** remain and the defect rate
rises from 19.3 % to **22.5 %** (about 1 : 3.4), because most removed copies were small
clean functions.

**Split.** One stratified split with a fixed seed: training 5,346 functions (60 %), validation
1,782 (20 %), test 1,783 (20 %, locked until the final evaluation). All exploration, cross-
validation (the *same* 5 stratified folds for every model) and tuning use the training set only.

**Exploration (training set).** All metrics are strongly right-skewed (skew up to 36; at most 3.5 after
`log1p`). The defect rate rises almost steadily with size, from about 11 % in the smallest tenth of the
functions to about 51 % in the largest (Figure 1). The metrics are highly redundant – 25 of 210 metric pairs
have |ρ| > 0.95, and eight Halstead measures are computed from four counts – while no single metric is
strongly related to the label (the best, `loc`, has Spearman ρ = 0.27): a weak-signal problem.

<div class="fig">

![Defect rate by size](../figures/B5_defect_rate_vs_size.png)

**Figure 1.** Defect rate by size and by cyclomatic complexity (ten equal-size groups, training set) and by
whether the Halstead values were measured.

</div>

**Preprocessing.** Every step that learns from data sits inside a scikit-learn pipeline (Pedregosa et al.,
2011), so in cross-validation it is fitted on the training folds only: median imputation for all models,
`log1p` and standardisation for the scale-sensitive ones (linear models, Naive Bayes, k-NN, SVMs). The
eight derived Halstead measures were dropped after a comparison on the same folds showed no loss for any
family; all models use the remaining **14 features** (13 measured metrics + the flag).

## 3 Method

**Baselines.** A dummy model that ranks all functions equally (PR-AUC = defect rate, 0.225); the
**McCabe rule** `v(g) > 10`, the classic threshold of McCabe (1976), which learns nothing and reaches
0.376 ± 0.016 in CV (recall 0.31, precision 0.41); and a plain logistic
regression (0.432, but recall only 0.13 at the default threshold 0.5).

**Models.** Seven families from the course, eight models: logistic regression, Gaussian Naive Bayes – the classic learner
of defect prediction (Menzies et al., 2007), k-nearest neighbours, SVMs with a linear and an RBF kernel, a
decision tree, a random forest and histogram gradient boosting. The data violates some of their assumptions:
the metrics are far from independent (Naive Bayes), redundant metrics give one aspect double weight in
distances (k-NN), and conflicting labels put contradicting neighbours side by side.

**Tuning and selection.** Every model gets the same budget: a randomized search over 20 candidates from wide,
log-scaled ranges, each scored with PR-AUC on the same 5 folds. Rebalancing is *not* part of the search; it
is the subject of the twist (Section 5). Each tuned model is then refitted on the whole training set and
scored once on the validation set, to check that the search did not overfit the folds.

## 4 Model selection

<div class="fig">

![Tuned models](../figures/E1_tuned_models.png)

**Figure 2.** PR-AUC of the tuned families: 5-fold CV on the training set (mean ± sd) and the validation set.

</div>

<div class="tbl">

**Table 1.** PR-AUC before and after tuning (5-fold CV, training set) and on the validation set.

| Family | CV default | CV tuned (± sd) | Validation | Validation ROC-AUC |
|---|---|---|---|---|
| Random forest | 0.434 | 0.436 ± 0.022 | 0.430 | 0.715 |
| **Logistic regression** | 0.432 | **0.432 ± 0.025** | **0.417** | 0.703 |
| Gradient boosting | 0.406 | 0.427 ± 0.024 | 0.425 | 0.706 |
| k-NN | 0.384 | 0.413 ± 0.013 | 0.420 | 0.697 |
| Naive Bayes | 0.409 | 0.409 ± 0.019 | 0.392 | 0.679 |
| SVM, RBF kernel | 0.396 | 0.409 ± 0.014 | 0.398 | 0.653 |
| Decision tree | 0.366 | 0.383 ± 0.022 | 0.379 | 0.675 |
| SVM, linear kernel | 0.323 | 0.351 ± 0.016 | 0.294 | 0.562 |

</div>

Tuning helped the families with poor defaults most (k-NN, linear SVM, boosting, tree) and brought the field
together: the best three lie within 0.01 PR-AUC, less than half a standard deviation over the folds. The
validation scores confirm the CV ranking with small drops (at most 0.017), the expected optimism of picking
the best of 20 candidates – except for the linear SVM, which drops by 0.057 to 0.294
(ROC-AUC 0.56) and stays below the McCabe rule. Its search is also the only unstable result: a
rerun on another machine chose a different C and gave a validation PR-AUC about 0.04 higher, while every other
number of the report was reproduced exactly.

**Choice: logistic regression** (`C=1.27, l1_ratio=0.44`). The forest leads by 0.004 in CV and
0.013 on validation, but the lead does not hold fold by fold: on the paired folds the forest is
better in only 2 of 5, with differences from -0.019 to +0.030. With performance
and stability tied, the decision goes to cost and interpretability: the logistic regression fits in a fraction
of a second, has one coefficient per metric and outputs probabilities by construction; a forest of 300 trees
can only be explained indirectly.

## 5 Twist: the imbalance study

### 5.1 Rebalancing the training data

Four techniques were compared with no rebalancing: class weights (`balanced`: a defective function weighs
3.4 times a clean one), random oversampling (ROS), random undersampling (RUS) and SMOTE (Chawla et al.,
2002), all from imbalanced-learn (Lemaître et al., 2017). The sampler sits inside the pipeline, so only the
training part of each fold is resampled and the held-out fold keeps its real balance – resampling before the
split would put copies or synthetic neighbours of one function on both sides. Because the effect may depend
on the loss, three learners were tested: the chosen logistic regression (log-loss), the random forest and the
linear SVM (hinge loss).

<div class="tbl">

**Table 2.** Rebalancing, 5-fold CV on the training set. Recall and F2 at the default rule (probability 0.5,
SVM score 0); Brier score = mean squared error of the probability (lower is better).

| Learner | Technique | PR-AUC | ROC-AUC | Recall | Precision | F2 | Brier |
|---|---|---|---|---|---|---|---|
| Logistic regression | none | 0.432 | 0.692 | 0.131 | 0.620 | 0.156 | 0.157 |
| | class weights | 0.431 | 0.692 | 0.591 | 0.358 | 0.523 | 0.219 |
| | ROS | 0.431 | 0.691 | 0.591 | 0.358 | 0.523 | 0.219 |
| | RUS | 0.428 | 0.690 | 0.591 | 0.350 | 0.519 | 0.220 |
| | SMOTE | 0.426 | 0.690 | 0.609 | 0.356 | 0.533 | 0.219 |
| Random forest | none | 0.436 | 0.696 | 0.165 | 0.584 | 0.193 | 0.157 |
| | class weights | 0.435 | 0.693 | 0.517 | 0.394 | 0.487 | 0.199 |
| | ROS | 0.429 | 0.689 | 0.463 | 0.413 | 0.452 | 0.190 |
| | RUS | 0.417 | 0.687 | 0.602 | 0.343 | 0.523 | 0.222 |
| | SMOTE | 0.426 | 0.690 | 0.429 | 0.422 | 0.428 | 0.181 |
| SVM, linear kernel | none | 0.351 | 0.614 | 0.000 | 0.000 | 0.000 | – |
| | class weights | 0.417 | 0.685 | 0.567 | 0.355 | 0.506 | – |
| | ROS | 0.418 | 0.686 | 0.570 | 0.352 | 0.507 | – |
| | RUS | 0.414 | 0.682 | 0.568 | 0.348 | 0.504 | – |
| | SMOTE | 0.420 | 0.687 | 0.580 | 0.353 | 0.514 | – |

</div>

<div class="fig">

![Rebalancing](../figures/E3_rebalancing.png)

**Figure 3.** Ranking quality (PR-AUC) against the default operating point (F2 at 0.5) for each technique.

</div>

**For the probabilistic learners, rebalancing does not improve the ranking.** PR-AUC and ROC-AUC of the
logistic regression stay within 0.006 of the plain model; the forest even loses a little with undersampling
(which drops 55 % of every training fold) and SMOTE. What changes is the default operating point: at 0.5
the plain logistic regression finds only 13 % of the defective functions, the rebalanced ones
about 60 %. The price is the meaning of the probabilities: the Brier score rises from 0.157
to about 0.22, and the mean predicted probability on the validation set rises from 0.226 – the real
defect rate – to 0.47.

**For the logistic regression this is exact.** Class weights raise the intercept by 1.237, which is
ln 3.44 = 1.236, the logarithm of the class ratio, and leave the slopes nearly unchanged (correlation
0.998). Adding one constant to every log-odds keeps the order of the functions, so the ranking
metrics cannot change; only the point where the log-odds cross zero moves. Rebalancing a logistic regression
*is* moving its threshold.

**The hinge-loss SVM is the exception.** Without rebalancing it never predicts "defective" and ranks poorly
(PR-AUC 0.351, below the McCabe rule); with any technique it reaches about 0.42. The hinge loss does
not estimate a probability – its minimiser only tells on which side of p(x) = 0.5 a function lies (Lin,
2002). In JM1 almost every function has p(x) < 0.5 (the logistic regression gives 0.5 or more to only
4.6 % of the validation functions), so the best unweighted SVM is "clean everywhere" and its scores
carry little order. Class weights move its target boundary to p(x) ≈ 0.225, into the middle of the data.
Which technique is best? For the SVM all four are within 0.006 PR-AUC, so the simplest – class weights, no
extra or synthetic rows – is enough; for the probabilistic learners none is needed. This matches
Tantithamthavorn et al. (2020), who found on 101 defect data sets that rebalancing raises recall but does
not change AUC, and advised against it when the model is to be interpreted.

### 5.2 Moving the threshold instead

The chosen logistic regression is trained without rebalancing and the threshold is chosen on the validation
set (model fitted on the training set only). Figure 4 shows recall, precision and F2 for every threshold,
read as the share of functions flagged. The four rebalanced models at 0.5 land on the curve of the plain
model: the plain model with a lower threshold reaches the same point and keeps honest probabilities.

<div class="fig">

![Threshold](../figures/E4_threshold.png)

**Figure 4.** Validation set: recall, precision and F2 of the plain logistic regression for every threshold;
dots = rebalanced models at 0.5; crosses = recall and precision of the McCabe rule.

</div>

<div class="tbl">

**Table 3.** Operating points on the validation set.

| Operating point | Threshold | Flagged | Recall | Precision | F2 |
|---|---|---|---|---|---|
| default threshold | 0.500 | 4.6 % | 0.125 | 0.610 | 0.148 |
| best F2 | 0.144 | 71.3 % | 0.890 | 0.281 | 0.621 |
| flag every function | – | 100 % | 1.000 | 0.225 | 0.592 |
| **same share as the McCabe rule** | **0.326** | 17.7 % | **0.369** | **0.468** | 0.385 |
| McCabe rule `v(g) > 10` | – | 17.7 % | 0.329 | 0.418 | 0.344 |

</div>

The default threshold finds almost nothing. F2 alone, on the other hand, asks to review almost everything:
its optimum (t = 0.144) flags 71 % of the functions and is only 0.03 better than flagging
every function. This is a property of the measure: for a calibrated model the F1-optimal threshold is half
the best F1 (Lipton et al., 2014), and the same argument puts the F2-optimal threshold at a fifth of the best
F2 – here 0.124, close to the 0.144 found. Following Section 1, the review cost is therefore
made explicit as a **budget**: the model may flag as many functions as the McCabe rule flags today. Within
this budget (t = 0.326) it finds 36.9 % of the defective functions with precision 0.47,
against 32.9 % and 0.42 for the rule. The F2 optimum is kept as a second, high-recall
operating point.

## 6 Final evaluation on the test set

The final model is the tuned logistic regression without rebalancing, refitted on training + validation
(80 %); the two thresholds come from Section 5.2. The test set was used once. Intervals are 95 % bootstrap
intervals (2,000 resamples of the test functions, model and thresholds fixed).

<div class="tbl">

**Table 4.** Test set (1,783 functions, 402 defective).

| | PR-AUC | ROC-AUC | Flagged | Recall | Precision | F2 |
|---|---|---|---|---|---|---|
| dummy / flag every function | 0.225 | 0.500 | 100 % | 1.000 | 0.225 | 0.593 |
| McCabe rule `v(g) > 10` | 0.348 (0.309 – 0.394) | 0.634 | 18.3 % | 0.318 | 0.393 | 0.331 |
| **final model**, t = 0.326 (budget) | **0.417 (0.370 – 0.468)** | **0.698** | 17.2 % | 0.331 | 0.435 | 0.347 |
| final model, t = 0.144 (best F2) | same | same | 69.5 % | 0.871 | 0.282 | 0.615 |

</div>

The model ranks the test functions clearly better than `v(g)`: the PR-AUC difference to the McCabe ranking
has the interval 0.039 – 0.099, which excludes zero. The test PR-AUC equals the validation
PR-AUC (0.417) and is only 0.015 below the CV score – no sign of overfitting. At the
budget operating point the model finds 33.1 % of the defective functions (133 of 402; 173 of the
306 flagged functions are false alarms) with precision 0.43, against 31.8 % and
0.39 for the rule. Here the advantage is small: the interval of the recall difference
(-0.025 to +0.049) contains zero. The high-recall point finds 87 % of the defective
functions but flags 69 % of all functions. The Brier score (0.158 against 0.175 for
always predicting the defect rate) shows that the probabilities are informative and not inflated.

## 7 Analysis

**Learning curves (Figure 5).** The held-out PR-AUC of the logistic regression rises from 0.401
with 427 functions to 0.432 with 4,276, and at full size the training score is
only 0.007 above it: the model is limited by bias, not by data, and more data of the same kind would
hardly help. The forest memorises its training data (gap 0.34) and ends at the same height
(0.436). About 0.43 – 0.44 PR-AUC seems to be what these static metrics allow on JM1; the ceiling
comes from the weak signal and the label noise, not from model capacity.

<div class="fig">

![Learning curves](../figures/F1_learning_curves.png)

**Figure 5.** Learning curves (5-fold CV on the training set, mean ± sd).

</div>

**What the model relies on (Figure 6).** Shuffling the two line counts `loc` and `lOCode` together lowers the
validation PR-AUC by 0.126 (from 0.417); comment and blank lines follow (0.039);
operator/operand counts and control-flow metrics add little once size is known (0.013 –
0.016). The model is mostly a careful version of "bigger means riskier"; `v(g)` shares much of
its information with size (ρ = 0.77 with `loc`). Single coefficients must not be read one by one:
the largest belongs to `total_Opnd` and is negative (-0.875), although on its own a higher operand
count goes with more defects (ρ = 0.23); the model uses it to correct `loc` (+0.611) and
`uniq_Opnd` (+0.541), with which it correlates at ρ = 0.93. Grouped permutation
importance, which shuffles correlated metrics together, is the reliable view.

<div class="fig">

![Importance](../figures/F2_importance.png)

**Figure 6.** Grouped permutation importance on the validation set (20 repeats) and the coefficients of the
logistic regression (per standard deviation of the `log1p` metric).

</div>

**Errors and review effort (Figure 7).** At the budget operating point the model is essentially a size
filter: it finds 82 % of the defective functions with 65 lines or more, but none with up to 34
lines, although these hold 158 of the 402 defective test functions. Missed functions are small
(median 29 lines, found ones 129); false alarms are large clean functions (median
93 lines). 20 of the 269 missed functions have exactly the same metrics as a clean
function – no model on these features can get both right. If review effort is counted in **lines** instead
of functions, the picture changes (right panel): after 20 % of all lines, the model's own order finds only
9.7 % of the defective functions, `v(g)` 10.0 % and size 6.9 % – fewer than a random order
(20 %), because long functions use up the budget while their defect rate is only 42 % against
11 % for the shortest. Ordering the same predictions by **risk per line** finds 38 %. This is
the effort-aware view of defect prediction (Mende and Koschke, 2010); it needs no new model, only a different
order.

<div class="fig">

<div class="pair"><img src="../figures/F3_errors_by_size.png" alt="Errors by size"><img src="../figures/F4_effort.png" alt="Review effort"></div>

**Figure 7.** Left: test set, budget operating point, by size group. Right: share of defective test functions
found against the share of all lines of code reviewed, for four orders.

</div>

## 8 Limitations

The data comes from one C project of 2004; the model will not carry over to other systems without retraining.
The label means *reported* defects, so unreported ones count as clean. Despite the cleaning rules, further
quality problems of the NASA data may remain (Shepperd et al., 2013; Petrić et al., 2016). The split is random,
not by time; a model trained on old releases and tested on new ones would probably score lower. A single test
set of 1,783 functions gives intervals of about ± 0.05 PR-AUC. Review effort is approximated by the
number of lines.

## 9 Conclusion

Static code metrics predict defective functions only partly. The final logistic regression ranks the JM1 test
functions clearly better than chance and than the McCabe rule (PR-AUC 0.417 against 0.348), but
every good family stops at about 0.43, and the learning curves show that more data of the same kind would not
lift this ceiling. The imbalance twist gives a clear answer: for models that estimate probabilities,
rebalancing – class weights, oversampling, undersampling or SMOTE – does not improve the ranking; it moves
the operating point and distorts the probabilities, which choosing the threshold on validation data does
without side effects. Rebalancing is needed only for the hinge-loss SVM. The threshold itself should follow
the review budget, not the default 0.5 (finds 12 % of the defective functions) or F2 alone
(flags 71 %); and if review effort grows with the length of a function, ordering by risk per line
finds 38 % of the defective functions in 20 % of the code. Process metrics such as code churn and a
time-ordered evaluation are the natural next steps.

## References

<div class="refs">

Chawla, N. V., Bowyer, K. W., Hall, L. O., Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.

Halstead, M. H. (1977). *Elements of Software Science*. Elsevier North-Holland.

Lemaître, G., Nogueira, F., Aridas, C. K. (2017). Imbalanced-learn: a Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research*, 18(17), 1–5.

Lin, Y. (2002). Support vector machines and the Bayes rule in classification. *Data Mining and Knowledge Discovery*, 6(3), 259–275.

Lipton, Z. C., Elkan, C., Naryanaswamy, B. (2014). Optimal thresholding of classifiers to maximize F1 measure. In *Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2014)*, LNCS 8725, Springer, 225–239.

McCabe, T. J. (1976). A complexity measure. *IEEE Transactions on Software Engineering*, SE-2(4), 308–320.

Mende, T., Koschke, R. (2010). Effort-aware defect prediction models. In *Proc. 14th European Conference on Software Maintenance and Reengineering (CSMR)*, IEEE, 107–116.

Menzies, T., Greenwald, J., Frank, A. (2007). Data mining static code attributes to learn defect predictors. *IEEE Transactions on Software Engineering*, 33(1), 2–13.

Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Petrić, J., Bowes, D., Hall, T., Christianson, B., Baddoo, N. (2016). The jinx on the NASA software defect data sets. In *Proc. 20th International Conference on Evaluation and Assessment in Software Engineering (EASE)*, ACM, article 13.

Saito, T., Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432.

Sayyad Shirabad, J., Menzies, T. J. (2005). *The PROMISE Repository of Software Engineering Databases*. School of Information Technology and Engineering, University of Ottawa. http://promise.site.uottawa.ca/SERepository

Shepperd, M., Song, Q., Sun, Z., Mair, C. (2013). Data quality: some comments on the NASA software defect datasets. *IEEE Transactions on Software Engineering*, 39(9), 1208–1215.

Tantithamthavorn, C., Hassan, A. E., Matsumoto, K. (2020). The impact of class rebalancing techniques on the performance and interpretation of defect prediction models. *IEEE Transactions on Software Engineering*, 46(11), 1200–1219.

</div>
