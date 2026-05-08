"""Bootstrap ROC analysis for selected 7T SWI and 3T+rCBV models."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


df = pd.read_excel('data/野生vs突变 - 匿名.xlsx')
target_col = '组别'


models_def = [
    {'name': '7T <=2mm Microbleeds Count', 'cols': ['7T2mm以下出血灶个数'], 'group': '7T'},
    {'name': '7T <=2mm ITSS Score', 'cols': ['7T2mm以下ITSS评分'], 'group': '7T'},
    {'name': '7T >2mm Bleed Area', 'cols': ['7T2mm以上出血灶单层面积（mm²）'], 'group': '7T'},
    {'name': '3T <=2mm Microbleeds Count + rCBV', 'cols': ['3T2mm以下出血灶个数', 'rCBV'], 'group': '3T+rCBV'},
    {'name': '3T <=2mm ITSS Score + rCBV', 'cols': ['3T2mm以下ITSS评分', 'rCBV'], 'group': '3T+rCBV'},
    {'name': '3T >2mm Bleed Area + rCBV', 'cols': ['3T2mm以上出血灶单层面积（mm²）', 'rCBV'], 'group': '3T+rCBV'}
]


def compute_auc_ci(y_true, y_pred, n_bootstraps=1000, rng_seed=42):
    bootstrapped_scores = []
    rng = np.random.RandomState(rng_seed)
    for i in range(n_bootstraps):
        indices = rng.randint(0, len(y_pred), len(y_pred))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = roc_auc_score(y_true[indices], y_pred[indices])
        bootstrapped_scores.append(score)
    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()
    return sorted_scores[int(0.025 * len(sorted_scores))], sorted_scores[int(0.975 * len(sorted_scores))]

results = []

colors_all = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']


for i, m in enumerate(models_def):

    df_sub = df.dropna(subset=m['cols'] + [target_col])

    y = df_sub[target_col].values

    if set(y) == {1, 2}:
        y = y - 1

    if len(m['cols']) == 1:


        col = m['cols'][0]
        y_pred = df_sub[col].values


        auc_raw = roc_auc_score(y, y_pred)
        if auc_raw < 0.5:
            y_pred = -y_pred
            roc_auc = 1 - auc_raw
        else:
            roc_auc = auc_raw

        fpr, tpr, _ = roc_curve(y, y_pred)
    else:


        X = df_sub[m['cols']]
        clf = make_pipeline(StandardScaler(), LogisticRegression(solver='lbfgs', random_state=42))
        clf.fit(X, y)
        y_pred = clf.predict_proba(X)[:, 1]

        fpr, tpr, _ = roc_curve(y, y_pred)
        roc_auc = auc(fpr, tpr)

    ci_lower, ci_upper = compute_auc_ci(y, y_pred)


    m['fpr'] = fpr
    m['tpr'] = tpr
    m['auc'] = roc_auc
    m['color'] = colors_all[i]

    results.append({
        'Model': m['name'],
        'N': len(df_sub),
        'AUC': roc_auc,
        '95% CI Lower': ci_lower,
        '95% CI Upper': ci_upper
    })


results_df = pd.DataFrame(results)
results_df.to_csv('auc_results_spss_aligned.csv', index=False)
print("AUC results:\n", results_df.to_string())


plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.grid'] = False

def plot_roc(models_subset, filename, title):
    plt.figure(figsize=(8, 6))
    for m in models_subset:
        plt.plot(m['fpr'], m['tpr'], color=m['color'], lw=2,
                 label=f"{m['name']} (AUC = {m['auc']:.3f})")

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])


    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10, frameon=False)


    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


plot_roc([m for m in models_def if m['group'] == '7T'], 'roc_7t_spss.png', 'ROC Curves: 7T Features')


plot_roc([m for m in models_def if m['group'] == '3T+rCBV'], 'roc_3t_rcbv_spss.png', 'ROC Curves: 3T Features + rCBV')


plot_roc(models_def, 'roc_all_spss.png', 'ROC Curves: All Models')

print("\nROC figures saved as 300 dpi PNG files.")
