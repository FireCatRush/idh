"""Interobserver reliability analysis using ICC, weighted kappa, and Bland-Altman plots."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from scipy.stats import f
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.grid'] = True

def calculate_icc(v1, v2):
    n = len(v1)
    diffs = v1 - v2

    ms_w = np.sum(np.square(diffs)) / (2 * n)

    mean1 = np.mean(v1)
    mean2 = np.mean(v2)
    mean_total = (mean1 + mean2) / 2


    ss_between = np.sum((v1 - mean_total)**2) + np.sum((v2 - mean_total)**2)
    ms_b = (ss_between / (n - 1) - ms_w) / 2


    if (ms_b + ms_w) == 0:
        return 1.0, 1.0, 1.0

    icc = (ms_b - ms_w) / (ms_b + ms_w)


    f_value = ms_b / ms_w if ms_w != 0 else np.inf
    if f_value == np.inf:
        return icc, icc, icc

    f_lower = f_value / f.ppf(0.975, n-1, n)
    f_upper = f_value * f.ppf(0.975, n, n-1)
    icc_lower = (f_lower - 1) / (f_lower + 1)
    icc_upper = (f_upper - 1) / (f_upper + 1)

    return icc, icc_lower, icc_upper


def run_analysis(file1, file2):

    print(f"Loading reader measurement files:\n1: {file1}\n2: {file2}\n")
    df1 = pd.read_excel(file1)
    df2 = pd.read_excel(file2)

    continuous_cols = [
        '7T2mm以下出血灶个数', '7T2mm以上出血灶单层面积（mm²）',
        '3T2mm以下出血灶个数', '3T2mm以上出血灶单层面积（mm²）', 'rCBV'
    ]
    ordinal_cols = ['7T2mm以下ITSS评分', '3T2mm以下ITSS评分']

    results = []


    for col in continuous_cols:
        v1 = df1[col].dropna().values
        v2 = df2[col].dropna().values
        n = min(len(v1), len(v2))
        v1, v2 = v1[:n], v2[:n]


        r, p_pearson = stats.pearsonr(v1, v2)
        t_stat, p_ttest = stats.ttest_rel(v1, v2)


        icc, icc_lower, icc_upper = calculate_icc(v1, v2)


        if icc >= 0.90: icc_grade = "Excellent (极好)"
        elif icc >= 0.75: icc_grade = "Good (良好)"
        elif icc >= 0.50: icc_grade = "Moderate (中等)"
        else: icc_grade = "Poor (差)"

        results.append({
            '指标 (Variable)': col,
            '分析方法 (Method)': 'ICC + Pearson',
            'Pearson r': f"{r:.3f}",
            't-test p值 (系统误差)': f"{p_ttest:.3f}",
            '核心指标 (ICC / Kappa)': f"ICC={icc:.3f}",
            '95% CI': f"({icc_lower:.3f}, {icc_upper:.3f})",
            '一致性等级 (Grade)': icc_grade
        })


    for col in ordinal_cols:
        v1 = df1[col].dropna().values
        v2 = df2[col].dropna().values
        n = min(len(v1), len(v2))
        v1, v2 = v1[:n], v2[:n]

        kappa_quad = cohen_kappa_score(v1, v2, weights='quadratic')

        if kappa_quad >= 0.81: kappa_grade = "Almost perfect (几乎完美)"
        elif kappa_quad >= 0.61: kappa_grade = "Substantial (较高)"
        elif kappa_quad >= 0.41: kappa_grade = "Moderate (中等)"
        else: kappa_grade = "Slight (低)"

        results.append({
            '指标 (Variable)': col,
            '分析方法 (Method)': '加权 Kappa (Quadratic)',
            'Pearson r': "-",
            't-test p值 (系统误差)': "-",
            '核心指标 (ICC / Kappa)': f"Kappa={kappa_quad:.3f}",
            '95% CI': "-",
            '一致性等级 (Grade)': kappa_grade
        })


    results_df = pd.DataFrame(results)
    table_filename = "interobserver_reliability_results.xlsx"
    results_df.to_excel(table_filename, index=False)
    print("Reliability table saved to:", table_filename)
    print("-" * 80)
    print(results_df.to_string())
    print("-" * 80)


    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, col in enumerate(continuous_cols):
        ax = axes[i]
        v1 = df1[col].dropna().values
        v2 = df2[col].dropna().values
        n = min(len(v1), len(v2))
        v1, v2 = v1[:n], v2[:n]

        means = (v1 + v2) / 2
        diffs = v1 - v2
        md = np.mean(diffs)
        sd = np.std(diffs, ddof=1)

        ax.scatter(means, diffs, alpha=0.7, color='#2ca02c', edgecolors='k', s=45)
        ax.axhline(md, color='red', linestyle='-', lw=2, label=f'Mean Diff = {md:.2f}')
        ax.axhline(md + 1.96*sd, color='blue', linestyle='--', lw=1.5, label=f'+1.96 SD = {md+1.96*sd:.2f}')
        ax.axhline(md - 1.96*sd, color='blue', linestyle='--', lw=1.5, label=f'-1.96 SD = {md-1.96*sd:.2f}')

        ax.set_title(f'Bland-Altman: {col}', fontsize=11, fontweight='bold')
        ax.set_xlabel('平均值 (Mean of Raters)', fontsize=10)
        ax.set_ylabel('差值 (Difference)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.delaxes(axes[5])
    plt.suptitle('Bland-Altman Plots for Inter-Rater Reliability (Continuous Variables)',
                 fontsize=16, y=1.02, fontweight='bold')
    plt.tight_layout()

    plot_filename = "Bland_Altman_With_ICC.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Bland-Altman figure saved to: {plot_filename}")


run_analysis(r"data/1.xlsx", r"data/2.xlsx")
