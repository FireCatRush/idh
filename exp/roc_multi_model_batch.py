"""Batch ROC analysis for 3T, 7T, and rCBV predictors."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import os


file_path = 'data/野生vs突变 - 匿名.xlsx'
if not os.path.exists(file_path):
    print(f"not {file_path}")
    exit()

df = pd.read_excel(file_path)
target_col = '组别'


models_def = [
    {'name': '7T ≤2mm microhemorrhage count', 'cols': ['7T2mm以下出血灶个数'], 'group': '7T'},
    {'name': '7T ≤2mm ITSS grading', 'cols': ['7T2mm以下ITSS评分'], 'group': '7T'},
    {'name': '7T >2mm hemorrhagic foci area', 'cols': ['7T2mm以上出血灶单层面积（mm²）'], 'group': '7T'},

    {'name': '3T ≤2mm microhemorrhage count', 'cols': ['3T2mm以下出血灶个数'], 'group': '3T'},
    {'name': '3T ≤2mm ITSS grading', 'cols': ['3T2mm以下ITSS评分'], 'group': '3T'},
    {'name': '3T >2mm hemorrhagic foci area', 'cols': ['3T2mm以上出血灶单层面积（mm²）'], 'group': '3T'},

    {'name': '7T ≤2mm microhemorrhage count + rCBV', 'cols': ['7T2mm以下出血灶个数', 'rCBV'], 'group': '7T+rCBV'},
    {'name': '7T ≤2mm ITSS grading + rCBV', 'cols': ['7T2mm以下ITSS评分', 'rCBV'], 'group': '7T+rCBV'},
    {'name': '7T >2mm hemorrhagic foci area + rCBV', 'cols': ['7T2mm以上出血灶单层面积（mm²）', 'rCBV'], 'group': '7T+rCBV'},

    {'name': '3T ≤2mm microhemorrhage count + rCBV', 'cols': ['3T2mm以下出血灶个数', 'rCBV'], 'group': '3T+rCBV'},
    {'name': '3T ≤2mm ITSS grading + rCBV', 'cols': ['3T2mm以下ITSS评分', 'rCBV'], 'group': '3T+rCBV'},
    {'name': '3T >2mm hemorrhagic foci area + rCBV', 'cols': ['3T2mm以上出血灶单层面积（mm²）', 'rCBV'], 'group': '3T+rCBV'},

    {'name': 'rCBV', 'cols': ['rCBV'], 'group': 'rCBV'}
]

def compute_auc_ci(y_true, y_pred, n=1000, rng_seed=42):
    scores = []
    rng = np.random.RandomState(rng_seed)
    for i in range(n):

        indices = rng.randint(0, len(y_pred), len(y_pred))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = roc_auc_score(y_true[indices], y_pred[indices])
        scores.append(score)

    if not scores:
        return np.nan, np.nan

    sorted_scores = np.sort(np.array(scores))
    return sorted_scores[int(0.025 * len(sorted_scores))], sorted_scores[int(0.975 * len(sorted_scores))]


results = []
cmap_total = plt.get_cmap('tab20')
colors_all = [cmap_total(i) for i in np.linspace(0, 1, len(models_def))]

print("Calculating AUC values...")
for i, m in enumerate(models_def):
    df_sub = df.dropna(subset=m['cols'] + [target_col])

    if df_sub.empty:
        print(f"Skipping empty model: {m['name']}")
        continue


    y = df_sub[target_col].values
    if set(y) == {1, 2}:
        y = y - 1
    elif set(y) != {0, 1}:
        unique_y = np.unique(y)
        if len(unique_y) == 2:
            y = (y == unique_y[1]).astype(int)

    if len(m['cols']) == 1:
        y_pred = df_sub[m['cols'][0]].values
        auc_raw = roc_auc_score(y, y_pred)
        if auc_raw < 0.5:
            y_pred = -y_pred
            roc_auc = 1 - auc_raw
        else:
            roc_auc = auc_raw
    else:
        X = df_sub[m['cols']]
        clf = make_pipeline(StandardScaler(), LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42))
        clf.fit(X, y)
        y_pred = clf.predict_proba(X)[:, 1]
        roc_auc = roc_auc_score(y, y_pred)


    fpr, tpr, _ = roc_curve(y, y_pred)
    ci_lower, ci_upper = compute_auc_ci(y, y_pred)

    m['fpr'], m['tpr'], m['auc'] = fpr, tpr, roc_auc
    m['color_total'], m['N'] = colors_all[i], len(df_sub)

    results.append({
        'Model': m['name'], 'N': len(df_sub), 'AUC': roc_auc,
        'CI_lower': ci_lower, 'CI_upper': ci_upper
    })


plt.rcParams['font.family'] = 'sans-serif'

def plot_roc(models_subset, filename, title, use_high_contrast=False, target_name=None, dash_indices=None):
    models_subset = [m for m in models_subset if 'fpr' in m]
    if not models_subset: return

    plt.figure(figsize=(8, 6))
    ax = plt.gca()

    if use_high_contrast:
        sub_cmap = plt.get_cmap('tab10')
        sub_colors = [sub_cmap(i % 10) for i in range(len(models_subset))]
    else:
        sub_colors = [m['color_total'] for m in models_subset]

    for i, m in enumerate(models_subset):
        style = '-'
        width = 2.8

        if (dash_indices and i in dash_indices) or (target_name == "ITSS" and i == 1):
            style = '--'
            width = 2.4

        plt.plot(m['fpr'], m['tpr'], color=sub_colors[i], linestyle=style, lw=width,
                 label=f"{m['name']} (AUC = {m['auc'] + 1e-10:.3f})")

    plt.plot([0, 1], [0, 1], color='#7f8c8d', lw=1.5, linestyle=':')
    ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.01])
    ax.set_xticks(np.arange(0, 1.1, 0.2)); ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.tick_params(axis='both', which='major', direction='in', length=6, width=1.2, labelsize=11)

    plt.xlabel('False Positive Rate', fontsize=13, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=13, fontweight='bold')
    plt.title(title, fontsize=15, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=10.5, frameon=False)

    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()


def find_model(name):
    return next(m for m in models_def if m['name'] == name)


count_sel = [find_model('7T ≤2mm microhemorrhage count'), find_model('3T ≤2mm microhemorrhage count'), find_model('rCBV')]
plot_roc(count_sel, 'roc_count_comparison.png', 'ROC Comparison: Microhemorrhage Count', use_high_contrast=True, dash_indices=[1])


print("\n" + "-"*70)
print(f"{'Model':<45} | {'N':<5} | {'AUC':<10}")

for m in results:
    print(f"{m['Model']:<45} | {m['N']:<5} | {m['AUC']:.4f}")


print("\n3T vs 7T comparison")
base_models = [m for m in models_def if 'rCBV' not in m['name']]
plot_roc(
    models_subset=base_models,
    filename='ROC_3T_vs_7T_Base.png',
    title='ROC Comparison: 3T vs 7T Base Markers',
    use_high_contrast=True,
    dash_indices=[3, 4, 5]
)

print("\n3T, 7T, and rCBV comparison")

base_models = [m for m in models_def if 'rCBV' not in m['group']]

try:

    df_rcbv = df.dropna(subset=['rCBV', target_col])
    y_rcbv = df_rcbv[target_col].values
    if set(y_rcbv) == {1, 2}: y_rcbv = y_rcbv - 1

    y_pred_rcbv = df_rcbv['rCBV'].values
    rcbv_auc = roc_auc_score(y_rcbv, y_pred_rcbv)

    if rcbv_auc < 0.5:
        y_pred_rcbv = -y_pred_rcbv
        rcbv_auc = 1 - rcbv_auc

    fpr_rcbv, tpr_rcbv, _ = roc_curve(y_rcbv, y_pred_rcbv)

    rcbv_model = {
        'name': 'rCBV',
        'fpr': fpr_rcbv,
        'tpr': tpr_rcbv,
        'auc': rcbv_auc,
        'color_total': 'black'
    }

    combined_7_models = base_models + [rcbv_model]
    plot_roc(
        models_subset=combined_7_models,
        filename='ROC_3T_7T_rCBV_Combined.png',
        title='ROC: 3T, 7T and rCBV',
        use_high_contrast=True,
        dash_indices=[3, 4, 5]
    )


except Exception as e:
    print(f"{e}")
