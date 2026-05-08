"""SPSS-aligned ROC analysis with paired DeLong tests."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_curve
import os


class RocStats:
    @staticmethod
    def orient_scores(ground_truth, predictions):

        fpr, tpr, _ = roc_curve(ground_truth, predictions)
        auc_approx = np.trapz(tpr, fpr)

        if auc_approx < 0.5:

            return -predictions, True
        return predictions, False

    @staticmethod
    def auc_stats(ground_truth, predictions):
        n_pos = np.sum(ground_truth == 1)
        n_neg = np.sum(ground_truth == 0)

        x = predictions[ground_truth == 1]
        y = predictions[ground_truth == 0]

        v10 = np.mean(x[:, None] > y, axis=1) + 0.5 * np.mean(x[:, None] == y, axis=1)
        v01 = np.mean(x > y[:, None], axis=1) + 0.5 * np.mean(x == y[:, None], axis=1)

        auc_val = np.mean(v10)
        var = (np.var(v10, ddof=1) / n_pos) + (np.var(v01, ddof=1) / n_neg)
        se = np.sqrt(var)


        ci_lower = max(0.0, auc_val - 1.96 * se)
        ci_upper = min(1.0, auc_val + 1.96 * se)


        z_score_05 = (auc_val - 0.5) / (se + 1e-10)
        p_value_05 = 2 * (1 - stats.norm.cdf(abs(z_score_05)))

        return auc_val, se, ci_lower, ci_upper, p_value_05, v10, v01

    @classmethod
    def paired_test(cls, ground_truth, pred_a, pred_b):

        pred_a, flipped_a = cls.orient_scores(ground_truth, pred_a)
        pred_b, flipped_b = cls.orient_scores(ground_truth, pred_b)


        auc_a, se_a, ci_low_a, ci_up_a, p_05_a, v10_a, v01_a = cls.auc_stats(ground_truth, pred_a)
        auc_b, se_b, ci_low_b, ci_up_b, p_05_b, v10_b, v01_b = cls.auc_stats(ground_truth, pred_b)


        n_pos = np.sum(ground_truth == 1)
        n_neg = np.sum(ground_truth == 0)

        cov_10 = np.cov(v10_a, v10_b)[0, 1]
        cov_01 = np.cov(v01_a, v01_b)[0, 1]
        covariance = (cov_10 / n_pos) + (cov_01 / n_neg)


        diff = auc_a - auc_b
        denom = np.sqrt(max(1e-10, (se_a**2) + (se_b**2) - 2 * covariance))
        z_score = diff / denom
        p_value_diff = 2 * (1 - stats.norm.cdf(abs(z_score)))

        return {
            "pred_a_adjusted": pred_a,
            "pred_b_adjusted": pred_b,
            "flipped_a": flipped_a,
            "flipped_b": flipped_b,
            "a": {"auc": auc_a, "se": se_a, "ci_low": ci_low_a, "ci_up": ci_up_a, "p_05": p_05_a},
            "b": {"auc": auc_b, "se": se_b, "ci_low": ci_low_b, "ci_up": ci_up_b, "p_05": p_05_b},
            "diff_p_value": p_value_diff,
            "diff": diff
        }


class RocPlotter:
    @staticmethod
    def plot_roc(y_true, metrics_dict, title):
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False


        fpr_a, tpr_a, _ = roc_curve(y_true, metrics_dict["pred_a_adjusted"])
        fpr_b, tpr_b, _ = roc_curve(y_true, metrics_dict["pred_b_adjusted"])

        plt.figure(figsize=(6, 5))
        label_a = f'7T (AUC={metrics_dict["a"]["auc"]:.3f}, 95%CI {metrics_dict["a"]["ci_low"]:.3f}-{metrics_dict["a"]["ci_up"]:.3f})'
        label_b = f'3T (AUC={metrics_dict["b"]["auc"]:.3f}, 95%CI {metrics_dict["b"]["ci_low"]:.3f}-{metrics_dict["b"]["ci_up"]:.3f})'

        plt.plot(fpr_a, tpr_a, lw=2, label=label_a)
        plt.plot(fpr_b, tpr_b, lw=2, ls='--', label=label_b)
        plt.plot([0, 1], [0, 1], color='gray', lw=1, ls=':')


        p_text = f"DeLong P-value = {metrics_dict['diff_p_value']:.4f}"
        if metrics_dict['diff_p_value'] < 0.05:
            p_text += " (*)"
        plt.text(0.4, 0.2, p_text, fontsize=10, bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (1-Specificity)')
        plt.ylabel('True Positive Rate (Sensitivity)')
        plt.title(title)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()


def main():
    FILE_PATH = 'data/野生vs突变 - 匿名.xlsx'
    POS_CLASS = '胶母'

    if not os.path.exists(FILE_PATH):
        print(f"Error: file not found: {FILE_PATH}")
        return

    df = pd.read_excel(FILE_PATH)
    y_true = (df.iloc[:, 0] == POS_CLASS).astype(int).values

    test_groups = [
        {"display": "Bleeding Foci (<2mm)", "col_7t": "7T2mm以下出血灶个数", "col_3t": "3T2mm以下出血灶个数"},
        {"display": "ITSS Score (<2mm)", "col_7t": "7T2mm以下ITSS评分", "col_3t": "3T2mm以下ITSS评分"},
        {"display": "Area (>=2mm)", "col_7t": "7T2mm以上出血灶单层面积（mm²）", "col_3t": "3T2mm以上出血灶单层面积（mm²）"}
    ]

    print(f"\n{'='*100}")
    print(f"{'SPSS-Aligned ROC Analysis Results':^100}")
    print(f"{'='*100}")

    for group in test_groups:
        try:
            s7 = df[group['col_7t']].fillna(0).values
            s3 = df[group['col_3t']].fillna(0).values


            res = RocStats.paired_test(y_true, s7, s3)

            print(f"\nIndicator: {group['display']}")

            print(f"  [Individual AUC (H0: AUC=0.5)]")
            print(f"  {'Model':<5} | {'AUC':<6} | {'Std.Error':<9} | {'Asymp. Sig.':<11} | {'95% CI':<15} | {'Direction'}")

            dir_a = "Smaller is Pos" if res["flipped_a"] else "Larger is Pos"
            dir_b = "Smaller is Pos" if res["flipped_b"] else "Larger is Pos"

            m_a = res["a"]
            print(f"  {'7T':<5} | {m_a['auc']:.3f}  | {m_a['se']:.4f}    | {m_a['p_05']:.4f}      | {m_a['ci_low']:.3f}-{m_a['ci_up']:.3f} | {dir_a}")
            m_b = res["b"]
            print(f"  {'3T':<5} | {m_b['auc']:.3f}  | {m_b['se']:.4f}    | {m_b['p_05']:.4f}      | {m_b['ci_low']:.3f}-{m_b['ci_up']:.3f} | {dir_b}")


            sig = "*" if res['diff_p_value'] < 0.05 else ""
            print(f"  [Pairwise Comparison (DeLong Test)]")
            print(f"  AUC Diff: {abs(res['diff']):.4f} | P-Value: {res['diff_p_value']:.4f} {sig}\n")
            print("-" * 100)


            RocPlotter.plot_roc(y_true, res, group['display'])

        except KeyError as e:
            print(f"Error: missing column {e}")

if __name__ == "__main__":
    main()
