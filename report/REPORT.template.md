# Software Defect Prediction on NASA JM1, with an Imbalance Study

<div class="meta">

**Murad Babayev** · group M636i · Machine Learning, AZTU master's programme · December 2026  
Code and data: <https://github.com/XENOPHIR/SOFTWARE-DEFECT-PREDICTION> – the notebook
`SOFTWARE-DEFECT-PREDICTION.ipynb` reproduces every number and figure of this report (fixed seed 42; for the tuned linear SVM see Section 4).

</div>

<div class="abstract">

**Abstract.** Static code metrics of {rows_clean:,d} C functions from NASA's JM1 project are used to predict
which functions have a reported defect ({rate_clean:.1P} do). Seven model families (eight models) are compared on
the same folds and tuned with the same budget. The chosen model, an elastic-net logistic regression on log-transformed
metrics, reaches a test PR-AUC of {t_ap:.3f} (95 % interval {ap_lo:.3f} – {ap_hi:.3f}), against {mc_ap:.3f}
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
{rows_raw:,d} rows is one function with 21 metrics: McCabe's cyclomatic, essential and design complexity
(McCabe, 1976), Halstead's measures and their operator/operand counts (Halstead, 1977), and line counts.

**Quality and cleaning.** The NASA data sets have known quality problems (Shepperd et al., 2013; Petrić et
al., 2016), and JM1 shows them: {dup:,d} rows (18 %) are exact copies of other rows, 88 metric vectors occur
with both labels, 5 rows have missing values, and – after removing the copies – 972 functions with code have
a Halstead length of zero, i.e. their Halstead values were not measured. Three rules were fixed before any label was looked at: (R1) drop exact
duplicates – otherwise a function and its copy can sit in the training and the test set at once; (R2) drop
one corrupted row with fractional counts; (R3) set the unmeasured Halstead values to missing and add a flag
`halstead_missing`. Conflicting labels, small Halstead counting differences and very large functions were
kept on purpose: they are real. After cleaning, **{rows_clean:,d} functions** remain and the defect rate
rises from {rate_raw:.1P} to **{rate_clean:.1P}** (about 1 : 3.4), because most removed copies were small
clean functions.

**Split.** One stratified split with a fixed seed: training {n_train:,d} functions (60 %), validation
{n_val:,d} (20 %), test {n_test:,d} (20 %, locked until the final evaluation). All exploration, cross-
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

**Baselines.** A dummy model that ranks all functions equally (PR-AUC = defect rate, {dummy_cv:.3f}); the
**McCabe rule** `v(g) > 10`, the classic threshold of McCabe (1976), which learns nothing and reaches
{mc_cv:.3f} ± {mc_cv_sd:.3f} in CV (recall {mc_cv_rec:.2f}, precision {mc_cv_prec:.2f}); and a plain logistic
regression ({lr0_cv:.3f}, but recall only {lr0_rec:.2f} at the default threshold 0.5).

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
| Random forest | {T_rf_def:.3f} | {T_rf_cv:.3f} ± {T_rf_sd:.3f} | {T_rf_val:.3f} | {T_rf_roc:.3f} |
| **Logistic regression** | {T_lr_def:.3f} | **{T_lr_cv:.3f} ± {T_lr_sd:.3f}** | **{T_lr_val:.3f}** | {T_lr_roc:.3f} |
| Gradient boosting | {T_hgb_def:.3f} | {T_hgb_cv:.3f} ± {T_hgb_sd:.3f} | {T_hgb_val:.3f} | {T_hgb_roc:.3f} |
| k-NN | {T_knn_def:.3f} | {T_knn_cv:.3f} ± {T_knn_sd:.3f} | {T_knn_val:.3f} | {T_knn_roc:.3f} |
| Naive Bayes | {T_nb_def:.3f} | {T_nb_cv:.3f} ± {T_nb_sd:.3f} | {T_nb_val:.3f} | {T_nb_roc:.3f} |
| SVM, RBF kernel | {T_svmr_def:.3f} | {T_svmr_cv:.3f} ± {T_svmr_sd:.3f} | {T_svmr_val:.3f} | {T_svmr_roc:.3f} |
| Decision tree | {T_dt_def:.3f} | {T_dt_cv:.3f} ± {T_dt_sd:.3f} | {T_dt_val:.3f} | {T_dt_roc:.3f} |
| SVM, linear kernel | {T_svml_def:.3f} | {T_svml_cv:.3f} ± {T_svml_sd:.3f} | {T_svml_val:.3f} | {T_svml_roc:.3f} |

</div>

Tuning helped the families with poor defaults most (k-NN, linear SVM, boosting, tree) and brought the field
together: the best three lie within 0.01 PR-AUC, less than half a standard deviation over the folds. The
validation scores confirm the CV ranking with small drops (at most 0.017), the expected optimism of picking
the best of 20 candidates – except for the linear SVM, which drops by {svm_drop:.3f} to {svm_val:.3f}
(ROC-AUC {svm_roc:.2f}) and stays below the McCabe rule. Its search is also the only unstable result: a
rerun on another machine chose a different C and gave a validation PR-AUC about 0.04 higher, while every other
number of the report was reproduced exactly.

**Choice: logistic regression** (`{lr_params}`). The forest leads by {rf_lr_cv:.3f} in CV and
{rf_lr_val:.3f} on validation, but the lead does not hold fold by fold: on the paired folds the forest is
better in only {rf_wins_lr} of 5, with differences from {fold_min:+.3f} to {fold_max:+.3f}. With performance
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
| Logistic regression | none | {tw_lr_none_ap:.3f} | {tw_lr_none_roc:.3f} | {tw_lr_none_rec:.3f} | {tw_lr_none_prec:.3f} | {tw_lr_none_f2:.3f} | {tw_lr_none_brier:.3f} |
| | class weights | {tw_lr_cw_ap:.3f} | {tw_lr_cw_roc:.3f} | {tw_lr_cw_rec:.3f} | {tw_lr_cw_prec:.3f} | {tw_lr_cw_f2:.3f} | {tw_lr_cw_brier:.3f} |
| | ROS | {tw_lr_ros_ap:.3f} | {tw_lr_ros_roc:.3f} | {tw_lr_ros_rec:.3f} | {tw_lr_ros_prec:.3f} | {tw_lr_ros_f2:.3f} | {tw_lr_ros_brier:.3f} |
| | RUS | {tw_lr_rus_ap:.3f} | {tw_lr_rus_roc:.3f} | {tw_lr_rus_rec:.3f} | {tw_lr_rus_prec:.3f} | {tw_lr_rus_f2:.3f} | {tw_lr_rus_brier:.3f} |
| | SMOTE | {tw_lr_smote_ap:.3f} | {tw_lr_smote_roc:.3f} | {tw_lr_smote_rec:.3f} | {tw_lr_smote_prec:.3f} | {tw_lr_smote_f2:.3f} | {tw_lr_smote_brier:.3f} |
| Random forest | none | {tw_rf_none_ap:.3f} | {tw_rf_none_roc:.3f} | {tw_rf_none_rec:.3f} | {tw_rf_none_prec:.3f} | {tw_rf_none_f2:.3f} | {tw_rf_none_brier:.3f} |
| | class weights | {tw_rf_cw_ap:.3f} | {tw_rf_cw_roc:.3f} | {tw_rf_cw_rec:.3f} | {tw_rf_cw_prec:.3f} | {tw_rf_cw_f2:.3f} | {tw_rf_cw_brier:.3f} |
| | ROS | {tw_rf_ros_ap:.3f} | {tw_rf_ros_roc:.3f} | {tw_rf_ros_rec:.3f} | {tw_rf_ros_prec:.3f} | {tw_rf_ros_f2:.3f} | {tw_rf_ros_brier:.3f} |
| | RUS | {tw_rf_rus_ap:.3f} | {tw_rf_rus_roc:.3f} | {tw_rf_rus_rec:.3f} | {tw_rf_rus_prec:.3f} | {tw_rf_rus_f2:.3f} | {tw_rf_rus_brier:.3f} |
| | SMOTE | {tw_rf_smote_ap:.3f} | {tw_rf_smote_roc:.3f} | {tw_rf_smote_rec:.3f} | {tw_rf_smote_prec:.3f} | {tw_rf_smote_f2:.3f} | {tw_rf_smote_brier:.3f} |
| SVM, linear kernel | none | {tw_svm_none_ap:.3f} | {tw_svm_none_roc:.3f} | {tw_svm_none_rec:.3f} | {tw_svm_none_prec:.3f} | {tw_svm_none_f2:.3f} | – |
| | class weights | {tw_svm_cw_ap:.3f} | {tw_svm_cw_roc:.3f} | {tw_svm_cw_rec:.3f} | {tw_svm_cw_prec:.3f} | {tw_svm_cw_f2:.3f} | – |
| | ROS | {tw_svm_ros_ap:.3f} | {tw_svm_ros_roc:.3f} | {tw_svm_ros_rec:.3f} | {tw_svm_ros_prec:.3f} | {tw_svm_ros_f2:.3f} | – |
| | RUS | {tw_svm_rus_ap:.3f} | {tw_svm_rus_roc:.3f} | {tw_svm_rus_rec:.3f} | {tw_svm_rus_prec:.3f} | {tw_svm_rus_f2:.3f} | – |
| | SMOTE | {tw_svm_smote_ap:.3f} | {tw_svm_smote_roc:.3f} | {tw_svm_smote_rec:.3f} | {tw_svm_smote_prec:.3f} | {tw_svm_smote_f2:.3f} | – |

</div>

<div class="fig">

![Rebalancing](../figures/E3_rebalancing.png)

**Figure 3.** Ranking quality (PR-AUC) against the default operating point (F2 at 0.5) for each technique.

</div>

**For the probabilistic learners, rebalancing does not improve the ranking.** PR-AUC and ROC-AUC of the
logistic regression stay within 0.006 of the plain model; the forest even loses a little with undersampling
(which drops 55 % of every training fold) and SMOTE. What changes is the default operating point: at 0.5
the plain logistic regression finds only {lr_none_rec:.0P} of the defective functions, the rebalanced ones
about 60 %. The price is the meaning of the probabilities: the Brier score rises from {lr_none_brier:.3f}
to about 0.22, and the mean predicted probability on the validation set rises from {v05_mean:.3f} – the real
defect rate – to {vw_mean:.2f}.

**For the logistic regression this is exact.** Class weights raise the intercept by {w_shift:.3f}, which is
ln 3.44 = {w_log:.3f}, the logarithm of the class ratio, and leave the slopes nearly unchanged (correlation
{w_corr:.3f}). Adding one constant to every log-odds keeps the order of the functions, so the ranking
metrics cannot change; only the point where the log-odds cross zero moves. Rebalancing a logistic regression
*is* moving its threshold.

**The hinge-loss SVM is the exception.** Without rebalancing it never predicts "defective" and ranks poorly
(PR-AUC {svm_none:.3f}, below the McCabe rule); with any technique it reaches about 0.42. The hinge loss does
not estimate a probability – its minimiser only tells on which side of p(x) = 0.5 a function lies (Lin,
2002). In JM1 almost every function has p(x) < 0.5 (the logistic regression gives 0.5 or more to only
{v05_flag:.1P} of the validation functions), so the best unweighted SVM is "clean everywhere" and its scores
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
| default threshold | 0.500 | {v05_flag:.1P} | {v05_rec:.3f} | {v05_prec:.3f} | {v05_f2:.3f} |
| best F2 | {vf2_t:.3f} | {vf2_flag:.1P} | {vf2_rec:.3f} | {vf2_prec:.3f} | {vf2:.3f} |
| flag every function | – | 100 % | 1.000 | {vall_prec:.3f} | {vall_f2:.3f} |
| **same share as the McCabe rule** | **{vb_t:.3f}** | {vb_flag:.1P} | **{vb_rec:.3f}** | **{vb_prec:.3f}** | {vb_f2:.3f} |
| McCabe rule `v(g) > 10` | – | {vmc_flag:.1P} | {vmc_rec:.3f} | {vmc_prec:.3f} | {vmc_f2:.3f} |

</div>

The default threshold finds almost nothing. F2 alone, on the other hand, asks to review almost everything:
its optimum (t = {vf2_t:.3f}) flags {vf2_flag:.0P} of the functions and is only 0.03 better than flagging
every function. This is a property of the measure: for a calibrated model the F1-optimal threshold is half
the best F1 (Lipton et al., 2014), and the same argument puts the F2-optimal threshold at a fifth of the best
F2 – here {f2_fifth:.3f}, close to the {vf2_t:.3f} found. Following Section 1, the review cost is therefore
made explicit as a **budget**: the model may flag as many functions as the McCabe rule flags today. Within
this budget (t = {vb_t:.3f}) it finds {vb_rec:.1P} of the defective functions with precision {vb_prec:.2f},
against {vmc_rec:.1P} and {vmc_prec:.2f} for the rule. The F2 optimum is kept as a second, high-recall
operating point.

## 6 Final evaluation on the test set

The final model is the tuned logistic regression without rebalancing, refitted on training + validation
(80 %); the two thresholds come from Section 5.2. The test set was used once. Intervals are 95 % bootstrap
intervals (2,000 resamples of the test functions, model and thresholds fixed).

<div class="tbl">

**Table 4.** Test set ({n_test:,d} functions, {test_def} defective).

| | PR-AUC | ROC-AUC | Flagged | Recall | Precision | F2 |
|---|---|---|---|---|---|---|
| dummy / flag every function | {d_ap:.3f} | 0.500 | 100 % | 1.000 | {tall_prec:.3f} | {tall_f2:.3f} |
| McCabe rule `v(g) > 10` | {mc_ap:.3f} ({mc_lo:.3f} – {mc_hi:.3f}) | {mc_roc:.3f} | {tmc_flag:.1P} | {tmc_rec:.3f} | {tmc_prec:.3f} | {tmc_f2:.3f} |
| **final model**, t = {vb_t:.3f} (budget) | **{t_ap:.3f} ({ap_lo:.3f} – {ap_hi:.3f})** | **{t_roc:.3f}** | {tm_flag:.1P} | {tm_rec:.3f} | {tm_prec:.3f} | {tm_f2:.3f} |
| final model, t = {vf2_t:.3f} (best F2) | same | same | {tf_flag:.1P} | {tf_rec:.3f} | {tf_prec:.3f} | {tf_f2:.3f} |

</div>

The model ranks the test functions clearly better than `v(g)`: the PR-AUC difference to the McCabe ranking
has the interval {dif_lo:.3f} – {dif_hi:.3f}, which excludes zero. The test PR-AUC equals the validation
PR-AUC ({lr_val:.3f}) and is only {cv_test_gap:.3f} below the CV score – no sign of overfitting. At the
budget operating point the model finds {tm_rec:.1P} of the defective functions ({tp} of {test_def}; {fp} of the
{flagged_n} flagged functions are false alarms) with precision {tm_prec:.2f}, against {tmc_rec:.1P} and
{tmc_prec:.2f} for the rule. Here the advantage is small: the interval of the recall difference
({rd_lo:+.3f} to {rd_hi:+.3f}) contains zero. The high-recall point finds {tf_rec:.0P} of the defective
functions but flags {tf_flag:.0P} of all functions. The Brier score ({t_brier:.3f} against {d_brier:.3f} for
always predicting the defect rate) shows that the probabilities are informative and not inflated.

## 7 Analysis

**Learning curves (Figure 5).** The held-out PR-AUC of the logistic regression rises from {lc_lr_first:.3f}
with {lc_n_first} functions to {lc_lr_last:.3f} with {lc_n_last:,d}, and at full size the training score is
only {lc_lr_gap:.3f} above it: the model is limited by bias, not by data, and more data of the same kind would
hardly help. The forest memorises its training data (gap {lc_rf_gap:.2f}) and ends at the same height
({lc_rf_last:.3f}). About 0.43 – 0.44 PR-AUC seems to be what these static metrics allow on JM1; the ceiling
comes from the weak signal and the label noise, not from model capacity.

<div class="fig">

![Learning curves](../figures/F1_learning_curves.png)

**Figure 5.** Learning curves (5-fold CV on the training set, mean ± sd).

</div>

**What the model relies on (Figure 6).** Shuffling the two line counts `loc` and `lOCode` together lowers the
validation PR-AUC by {imp_size:.3f} (from {base_ap_val:.3f}); comment and blank lines follow ({imp_comment:.3f});
operator/operand counts and control-flow metrics add little once size is known ({imp_flow:.3f} –
{imp_tokens:.3f}). The model is mostly a careful version of "bigger means riskier"; `v(g)` shares much of
its information with size (ρ = {rho_vg_loc:.2f} with `loc`). Single coefficients must not be read one by one:
the largest belongs to `total_Opnd` and is negative ({c_topnd:.3f}), although on its own a higher operand
count goes with more defects (ρ = {rho_topnd:.2f}); the model uses it to correct `loc` ({c_loc:+.3f}) and
`uniq_Opnd` ({c_uopnd:+.3f}), with which it correlates at ρ = {rho_topnd_loc:.2f}. Grouped permutation
importance, which shuffles correlated metrics together, is the reliable view.

<div class="fig">

![Importance](../figures/F2_importance.png)

**Figure 6.** Grouped permutation importance on the validation set (20 repeats) and the coefficients of the
logistic regression (per standard deviation of the `log1p` metric).

</div>

**Errors and review effort (Figure 7).** At the budget operating point the model is essentially a size
filter: it finds {big_rec:.0P} of the defective functions with 65 lines or more, but none with up to 34
lines, although these hold {small_def} of the {test_def} defective test functions. Missed functions are small
(median {fn_loc:.0f} lines, found ones {tp_loc:.0f}); false alarms are large clean functions (median
{fp_loc:.0f} lines). {fn_conflict:.0f} of the {fn} missed functions have exactly the same metrics as a clean
function – no model on these features can get both right. If review effort is counted in **lines** instead
of functions, the picture changes (right panel): after 20 % of all lines, the model's own order finds only
{e_risk:.1P} of the defective functions, `v(g)` {e_mc:.1P} and size {e_size:.1P} – fewer than a random order
(20 %), because long functions use up the budget while their defect rate is only {big_rate:.0P} against
{small_rate:.0P} for the shortest. Ordering the same predictions by **risk per line** finds {e_line:.0P}. This is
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
set of {n_test:,d} functions gives intervals of about ± 0.05 PR-AUC. Review effort is approximated by the
number of lines.

## 9 Conclusion

Static code metrics predict defective functions only partly. The final logistic regression ranks the JM1 test
functions clearly better than chance and than the McCabe rule (PR-AUC {t_ap:.3f} against {mc_ap:.3f}), but
every good family stops at about 0.43, and the learning curves show that more data of the same kind would not
lift this ceiling. The imbalance twist gives a clear answer: for models that estimate probabilities,
rebalancing – class weights, oversampling, undersampling or SMOTE – does not improve the ranking; it moves
the operating point and distorts the probabilities, which choosing the threshold on validation data does
without side effects. Rebalancing is needed only for the hinge-loss SVM. The threshold itself should follow
the review budget, not the default 0.5 (finds {v05_rec:.0P} of the defective functions) or F2 alone
(flags {vf2_flag:.0P}); and if review effort grows with the length of a function, ordering by risk per line
finds {e_line:.0P} of the defective functions in 20 % of the code. Process metrics such as code churn and a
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
