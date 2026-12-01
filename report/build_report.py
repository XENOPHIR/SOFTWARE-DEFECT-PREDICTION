"""BUILDS THE REPORT: REPORT.template.md + numbers.json (WRITTEN BY THE NOTEBOOK) -> REPORT.md -> REPORT.pdf

    python report/build_report.py          NEEDS pandoc AND google-chrome (OR chromium) FOR THE PDF

EVERY NUMBER IN THE REPORT IS TAKEN FROM numbers.json, SO THE REPORT CANNOT DRIFT AWAY FROM THE NOTEBOOK.
"""

import json
import shutil
import string
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
n = json.loads((HERE / 'numbers.json').read_text(encoding='utf-8'))


class Formatter(string.Formatter):
    # {x:.1P} -> '17.2 %' (PERCENT WITH A SPACE, AS IN THE NOTEBOOK); {x:,d} -> '1,783'
    def format_field(self, value, spec):
        if spec.endswith('P'):
            return format(value * 100, spec[:-1] + 'f') + ' %'
        return format(value, spec)


tuned, twist, val, test = n['tuned'], n['twist'], n['ops_val'], n['ops_test']
rank, ci, lc = n['ranking_test'], n['ci'], n['learning']
LR, RF, HGB, SVM = 'Logistic regression', 'Random forest', 'Gradient boosting', 'SVM, linear kernel'
V = {
    # DATA
    'rows_raw': n['rows_raw'], 'rows_clean': n['rows_clean'], 'dup': n['duplicates'],
    'rate_raw': n['defect_rate_raw'], 'rate_clean': n['defect_rate_clean'],
    'n_train': n['n_train'], 'n_val': n['n_val'], 'n_test': n['n_test'], 'test_def': n['test_defective'],
    # BASELINES (CV ON THE TRAINING SET)
    'dummy_cv': n['baselines_cv']['Dummy (prior)']['PR-AUC'],
    'mc_cv': n['baselines_cv']['McCabe v(g) > 10']['PR-AUC'], 'mc_cv_sd': n['baselines_cv']['McCabe v(g) > 10']['PR-AUC sd'],
    'mc_cv_rec': n['baselines_cv']['McCabe v(g) > 10']['recall'],
    'mc_cv_prec': n['baselines_cv']['McCabe v(g) > 10']['precision'],
    'lr0_cv': n['baselines_cv']['Logistic regression']['PR-AUC'],
    'lr0_rec': n['baselines_cv']['Logistic regression']['recall'],
    # TUNING
    'rf_cv': tuned[RF]['CV tuned'], 'rf_sd': tuned[RF]['sd'], 'rf_val': tuned[RF]['validation'],
    'lr_cv': tuned[LR]['CV tuned'], 'lr_sd': tuned[LR]['sd'], 'lr_val': tuned[LR]['validation'],
    'hgb_cv': tuned[HGB]['CV tuned'], 'hgb_sd': tuned[HGB]['sd'], 'hgb_val': tuned[HGB]['validation'],
    'svm_val': tuned[SVM]['validation'], 'svm_drop': tuned[SVM]['CV - val'], 'svm_roc': tuned[SVM]['val ROC-AUC'],
    'lr_params': tuned[LR]['best parameters'],
    'rf_lr_cv': tuned[RF]['CV tuned'] - tuned[LR]['CV tuned'], 'rf_lr_val': tuned[RF]['validation'] - tuned[LR]['validation'],
    'rf_wins_lr': sum(d > 0 for d in n['fold_top3'][f'{RF} - {LR}']),
    'rf_wins_hgb': sum(d > 0 for d in n['fold_top3'][f'{RF} - {HGB}']),
    'fold_min': min(n['fold_top3'][f'{RF} - {LR}']), 'fold_max': max(n['fold_top3'][f'{RF} - {LR}']),
    # TWIST, PART 1
    'w_shift': n['intercept']['weighted'] - n['intercept']['plain'], 'w_log': n['intercept']['log_ratio'],
    'w_corr': n['intercept']['slope_corr'],
    'lr_none_rec': twist[f'{LR} | none']['recall'], 'lr_none_prec': twist[f'{LR} | none']['precision'],
    'lr_none_brier': twist[f'{LR} | none']['Brier'],
    'svm_none': twist[f'{SVM} | none']['PR-AUC'],
    # TWIST, PART 2 (VALIDATION)
    'v05_flag': val['none, t = 0.5']['flagged'], 'v05_rec': val['none, t = 0.5']['recall'],
    'v05_mean': val['none, t = 0.5']['mean probability'], 'vw_mean': val['class weights, t = 0.5']['mean probability'],
    'vf2': val['no rebalancing, t with the best F2']['F2'], 'vf2_t': n['thresholds']['t_f2'],
    'vf2_flag': val['no rebalancing, t with the best F2']['flagged'],
    'vf2_rec': val['no rebalancing, t with the best F2']['recall'],
    'vf2_prec': val['no rebalancing, t with the best F2']['precision'],
    'vall_f2': val['flag every function']['F2'],
    'vb_t': n['thresholds']['t_budget'], 'vb_flag': val['no rebalancing, same share as McCabe']['flagged'],
    'vb_rec': val['no rebalancing, same share as McCabe']['recall'],
    'vb_prec': val['no rebalancing, same share as McCabe']['precision'],
    'vmc_rec': val['McCabe rule v(g) > 10']['recall'], 'vmc_prec': val['McCabe rule v(g) > 10']['precision'],
    'f2_fifth': val['no rebalancing, t with the best F2']['F2'] / 5,
    'v05_prec': val['none, t = 0.5']['precision'], 'v05_f2': val['none, t = 0.5']['F2'],
    'vb_f2': val['no rebalancing, same share as McCabe']['F2'], 'vmc_f2': val['McCabe rule v(g) > 10']['F2'],
    'vmc_flag': val['McCabe rule v(g) > 10']['flagged'], 'vall_prec': val['flag every function']['precision'],
    # TEST
    't_ap': rank['final model']['PR-AUC'], 't_roc': rank['final model']['ROC-AUC'], 't_brier': rank['final model']['Brier'],
    'mc_ap': rank['McCabe v(g) as a score']['PR-AUC'], 'mc_roc': rank['McCabe v(g) as a score']['ROC-AUC'],
    'd_ap': rank['dummy (defect rate)']['PR-AUC'], 'd_brier': rank['dummy (defect rate)']['Brier'],
    'ap_lo': ci['PR-AUC, final model'][0], 'ap_hi': ci['PR-AUC, final model'][1],
    'mc_lo': ci['PR-AUC, McCabe'][0], 'mc_hi': ci['PR-AUC, McCabe'][1],
    'dif_lo': ci['PR-AUC difference'][0], 'dif_hi': ci['PR-AUC difference'][1],
    'rd_lo': ci['recall difference'][0], 'rd_hi': ci['recall difference'][1],
    'tm_flag': test['main']['flagged'], 'tm_rec': test['main']['recall'], 'tm_prec': test['main']['precision'],
    'tm_f2': test['main']['F2'],
    'tf_flag': test['f2']['flagged'], 'tf_rec': test['f2']['recall'], 'tf_prec': test['f2']['precision'],
    'tf_f2': test['f2']['F2'],
    'tmc_flag': test['mccabe']['flagged'], 'tmc_rec': test['mccabe']['recall'], 'tmc_prec': test['mccabe']['precision'],
    'tmc_f2': test['mccabe']['F2'], 'tall_f2': test['all']['F2'], 'tall_prec': test['all']['precision'],
    'flagged_n': n['confusion']['tp'] + n['confusion']['fp'], 'cv_test_gap': tuned[LR]['CV tuned'] - rank['final model']['PR-AUC'],
    'tp': n['confusion']['tp'], 'fp': n['confusion']['fp'], 'fn': n['confusion']['fn'], 'tn': n['confusion']['tn'],
    # ANALYSIS
    'lc_lr_first': lc[LR]['first_val'], 'lc_lr_last': lc[LR]['last_val'], 'lc_n_first': lc[LR]['first_n'],
    'lc_n_last': lc[LR]['last_n'], 'lc_lr_gap': lc[LR]['last_train'] - lc[LR]['last_val'],
    'lc_rf_first': lc[RF]['first_val'], 'lc_rf_last': lc[RF]['last_val'], 'lc_rf_gap': lc[RF]['last_train'] - lc[RF]['last_val'],
    'imp_size': n['importance']['size in lines: loc, lOCode'],
    'imp_comment': n['importance']['comment and blank lines'],
    'imp_tokens': n['importance']['size in tokens: operators, operands'],
    'imp_flow': n['importance']['control flow: v(g), ev(g), iv(g), branchCount'],
    'base_ap_val': n['base_ap_val'],
    'c_loc': n['coef']['loc'], 'c_uopnd': n['coef']['uniq_Opnd'], 'c_topnd': n['coef']['total_Opnd'],
    'rho_topnd': n['rho']['total_Opnd_label'], 'rho_topnd_loc': n['rho']['total_Opnd_loc'], 'rho_vg_loc': n['rho']['vg_loc'],
    'small_def': n['small_missed']['defective'],
    'big_rec': list(n['by_size'].values())[-1]['defects found (recall)'],
    'big_rate': list(n['by_size'].values())[-1]['defect rate'], 'small_rate': list(n['by_size'].values())[0]['defect rate'],
    'fn_loc': n['errors']['missed (FN)']['median_loc'], 'tp_loc': n['errors']['found (TP)']['median_loc'],
    'fp_loc': n['errors']['false alarm (FP)']['median_loc'], 'fn_conflict': n['errors']['missed (FN)']['label_conflict'],
    'e_line': n['effort_at20']['model risk per line'], 'e_risk': n['effort_at20']['model risk'],
    'e_mc': n['effort_at20']['McCabe v(g)'], 'e_size': n['effort_at20']['size, largest first'],
}
LEARNER = {LR: 'lr', RF: 'rf', SVM: 'svm'}
TECHNIQUE = {'none': 'none', 'class weights': 'cw', 'random oversampling': 'ros', 'random undersampling': 'rus',
             'SMOTE': 'smote'}
METRIC = {'PR-AUC': 'ap', 'ROC-AUC': 'roc', 'recall': 'rec', 'precision': 'prec', 'F2': 'f2', 'Brier': 'brier'}
for k, kk in LEARNER.items():              # TABLE 2: tw_<learner>_<technique>_<metric>, e.g. tw_lr_cw_ap
    for t, tt in TECHNIQUE.items():
        for m, mm in METRIC.items():
            V[f'tw_{kk}_{tt}_{mm}'] = twist[f'{k} | {t}'].get(m, float('nan'))
FAMILY = {LR: 'lr', 'Naive Bayes': 'nb', 'k-NN': 'knn', SVM: 'svml', 'SVM, RBF kernel': 'svmr',
          'Decision tree': 'dt', RF: 'rf', HGB: 'hgb'}
COLUMN = {'CV default': 'def', 'CV tuned': 'cv', 'sd': 'sd', 'validation': 'val', 'val ROC-AUC': 'roc'}
for k, kk in FAMILY.items():               # TABLE 1: T_<family>_<column>, e.g. T_lr_cv
    for c, cc in COLUMN.items():
        V[f'T_{kk}_{cc}'] = tuned[k][c]

text = Formatter().vformat((HERE / 'REPORT.template.md').read_text(encoding='utf-8'), (), V)
(HERE / 'REPORT.md').write_text(text, encoding='utf-8')
print('report/REPORT.md written')

CSS = """
@page { size: A4; margin: 16mm 17mm 16mm 17mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 11pt; line-height: 1.38; color: #111; }
h1 { font-size: 18pt; color: #00838f; margin: 0 0 4pt; line-height: 1.2; }
h2 { font-size: 13.5pt; color: #00838f; border-bottom: 1.5pt solid #00acc1; padding-bottom: 2pt;
     margin: 16pt 0 6pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 11pt 0 4pt; page-break-after: avoid; }
p { margin: 0 0 6pt; text-align: left; }
ul, ol { margin: 0 0 6pt; padding-left: 16pt; }
li { margin-bottom: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt; font-size: 9.5pt; page-break-inside: avoid; }
th { background: #e0f7fa; text-align: left; }
th, td { border: 0.6pt solid #b0bec5; padding: 2.5pt 4pt; vertical-align: top; }
code { font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 0.9em; background: #f1f5f6; padding: 0 2pt; }
img { max-width: 100%; display: block; margin: 4pt auto 2pt; page-break-inside: avoid; }
.fig { page-break-inside: avoid; margin: 6pt 0 8pt; }
.fig p { font-size: 9.5pt; color: #333; margin: 2pt 0 0; }
.tbl { page-break-inside: avoid; margin: 8pt 0 4pt; }
.tbl p { font-size: 9.5pt; color: #333; margin: 0 0 3pt; }
.pair { display: flex; gap: 8pt; align-items: flex-start; }
.pair img { width: 49%; margin: 0; }
.meta { color: #333; margin-bottom: 8pt; }
.abstract { background: #f3fbfc; border-left: 3pt solid #00acc1; padding: 6pt 9pt; margin: 6pt 0 10pt; }
.refs p { padding-left: 14pt; text-indent: -14pt; font-size: 10pt; margin-bottom: 3pt; }
"""


def chrome():
    for name in ('google-chrome', 'chromium', 'chromium-browser', 'chrome'):
        if shutil.which(name):
            return name
    return None


browser = chrome()
if not shutil.which('pandoc') or browser is None:
    sys.exit('pandoc or Chrome not found: REPORT.md is written, the PDF is not')
css, html, pdf = HERE / 'report.print.css', HERE / 'report.print.html', HERE / 'REPORT.pdf'
css.write_text(CSS, encoding='utf-8')
subprocess.run(['pandoc', 'REPORT.md', '-f', 'gfm', '-t', 'html5', '-s', '--metadata', 'title=REPORT', '-V', 'title=',
                '-c', css.name, '-o', html.name], check=True, cwd=HERE)
subprocess.run([browser, '--headless=new', '--no-sandbox', '--disable-gpu', '--no-pdf-header-footer',
                f'--print-to-pdf={pdf}', html.as_uri()], check=True, capture_output=True)
html.unlink()
css.unlink()
print('report/REPORT.pdf written')
