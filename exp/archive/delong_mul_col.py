"""ROC analysis and paired DeLong comparison for selected imaging predictors."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression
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
            "a": {"auc": auc_a, "se": se_a, "ci_low": ci_low_a, "ci_up": ci_up_a, "p_05": p_05_a},
            "b": {"auc": auc_b, "se": se_b, "ci_low": ci_low_b, "ci_up": ci_up_b, "p_05": p_05_b},
            "diff_p_value": p_value_diff,
            "diff": diff
        }


class RocPlotter:
    @staticmethod
    def plot_roc(y_true, metrics_dict, title, name_a="Model A", name_b="Model B", name_c="Model C", fpr_c=None, tpr_c=None, auc_c=None, ci_low_c=None, ci_up_c=None):
        plt.rcParams['font.family'] = 'sans-serif'

        fpr_a, tpr_a, _ = roc_curve(y_true, metrics_dict["pred_a_adjusted"])
        fpr_b, tpr_b, _ = roc_curve(y_true, metrics_dict["pred_b_adjusted"])

        plt.figure(figsize=(8, 6))
        ax = plt.gca()

        label_a = f'{name_a} (AUC: {metrics_dict["a"]["auc"]:.3f}; 95% CI: {metrics_dict["a"]["ci_low"]:.3f}-{metrics_dict["a"]["ci_up"]:.3f})'
        label_b = f'{name_b} (AUC: {metrics_dict["b"]["auc"]:.3f}; 95% CI: {metrics_dict["b"]["ci_low"]:.3f}-{metrics_dict["b"]["ci_up"]:.3f})'

        plt.plot(fpr_a, tpr_a, lw=2.8, color='#1f77b4', label=label_a)


        if fpr_c is not None and tpr_c is not None:
            label_c = f'{name_c} (AUC: {auc_c:.3f}; 95% CI: {ci_low_c:.3f}-{ci_up_c:.3f})'
            plt.plot(fpr_c, tpr_c, lw=2.8, color='#2ca02c', ls='solid', label=label_c)
        plt.plot(fpr_b, tpr_b, lw=2.8, color='#ff7f0e', ls='solid', label=label_b)

        plt.plot([0, 1], [0, 1], color='#7f8c8d', lw=1.5, linestyle=':', label="_nolegend_")


        ax.set_xlim([-0.01, 1.01])
        ax.set_ylim([-0.01, 1.01])
        ax.set_xticks(np.arange(0, 1.1, 0.2))
        ax.set_yticks(np.arange(0, 1.1, 0.2))
        ax.tick_params(axis='both', which='major', direction='in', length=6, width=1.2, labelsize=11)

        plt.xlabel('False Positive Rate', fontsize=13, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=13, fontweight='bold')
        plt.title(title, fontsize=15, fontweight='bold', pad=15)


        plt.legend(loc="lower right", frameon=False, fontsize=10.5, edgecolor='black', labelspacing=0.6)


        plt.grid(False)

        plt.tight_layout()
        plt.show()


def eval_auc(df, target_col, pos_class, feature_cols):
    df_valid = df.dropna(subset=[target_col] + feature_cols).copy()
    y_true = (df_valid[target_col] == pos_class).astype(int).values
    X = df_valid[feature_cols].values

    lr = LogisticRegression(solver='lbfgs')
    lr.fit(X, y_true)
    prob = lr.predict_proba(X)[:, 1]

    prob_adj, is_flipped = RocStats.orient_scores(y_true, prob)
    auc_val, se, ci_low, ci_up, p_05, _, _ = RocStats.auc_stats(y_true, prob_adj)

    return len(df_valid), auc_val, se, ci_low, ci_up, p_05


def main():

    FILE_PATH = 'data/野生vs突变 - 匿名.xlsx'
    POS_CLASS = '胶母'

    display_name_a = "7T ≤2mm microhemorrhage count"
    display_name_b = "rCBV"
    display_name_c = "3T ≤2mm microhemorrhage count"

    cols_a = ["7T2mm以下出血灶个数"]
    cols_b = ["rCBV"]
    cols_c = ["3T2mm以下出血灶个数"]

    if not os.path.exists(FILE_PATH):
        print(f"Error: File not found at {FILE_PATH}")
        return

    df = pd.read_excel(FILE_PATH)
    target_col = df.columns[0]

    try:
        n_a, auc_a, se_a, ci_low_a, ci_up_a, p_05_a = eval_auc(df, target_col, POS_CLASS, cols_a)
        n_b, auc_b, se_b, ci_low_b, ci_up_b, p_05_b = eval_auc(df, target_col, POS_CLASS, cols_b)
        n_c, auc_c, se_c, ci_low_c, ci_up_c, p_05_c = eval_auc(df, target_col, POS_CLASS, cols_c)

        print(f"\n{'='*90}")
        print(f"{'ROC Analysis: Independent Evaluation (Max Sample)':^90}")
        print(f"{'='*90}")
        print(f"{'Model':<25} | {'N':<5} | {'AUC':<6} | {'P-value':<10} | {'95% CI':<15}")
        print(f"{'-'*90}")
        print(f"{display_name_a:<25} | {n_a:<5} | {auc_a:.3f} | {p_05_a:.4f} | {ci_low_a:.3f}-{ci_up_a:.3f}")
        print(f"{display_name_b:<25} | {n_b:<5} | {auc_b:.3f} | {p_05_b:.4f} | {ci_low_b:.3f}-{ci_up_b:.3f}")
        print(f"{display_name_c:<25} | {n_c:<5} | {auc_c:.3f} | {p_05_c:.4f} | {ci_low_c:.3f}-{ci_up_c:.3f}")


        df_paired = df.dropna(subset=[target_col] + cols_a + cols_b + cols_c).copy()
        y_true_p = (df_paired[target_col] == POS_CLASS).astype(int).values


        prob_a = LogisticRegression().fit(df_paired[cols_a].values, y_true_p).predict_proba(df_paired[cols_a].values)[:, 1]
        prob_b = LogisticRegression().fit(df_paired[cols_paired := cols_b].values, y_true_p).predict_proba(df_paired[cols_b].values)[:, 1]
        prob_c = LogisticRegression().fit(df_paired[cols_c].values, y_true_p).predict_proba(df_paired[cols_c].values)[:, 1]


        res_paired = RocStats.paired_test(y_true_p, prob_a, prob_b)


        prob_c_adj, _ = RocStats.orient_scores(y_true_p, prob_c)
        auc_c_p, se_c_p, ci_l_c, ci_u_c, _, _, _ = RocStats.auc_stats(y_true_p, prob_c_adj)
        fpr_c, tpr_c, _ = roc_curve(y_true_p, prob_c_adj)

        print(f"\n\n{'='*90}")
        print(f"{'Pairwise Comparison (Intersected Sample N=' + str(len(df_paired)) + ')':^90}")
        print(f"{'='*90}")
        print(f"Comparison: {display_name_a} vs {display_name_b}")
        print(f"DeLong Test P-value: {res_paired['diff_p_value']:.4f}")
        if res_paired['diff_p_value'] < 0.05:
            print("Status: Statistically Significant Difference (*)")
        else:
            print("Status: No Significant Difference")
        print(f"{'='*90}\n")


        RocPlotter.plot_roc(
            y_true_p, res_paired,
            title="ROC Curve Comparison for Glioma Mutation Diagnosis",
            name_a=display_name_a, name_b=display_name_b, name_c=display_name_c,
            fpr_c=fpr_c, tpr_c=tpr_c, auc_c=auc_c_p, ci_low_c=ci_l_c, ci_up_c=ci_u_c
        )

    except Exception as e:
        print(f"Error during execution: {e}")

if __name__ == "__main__":
    main()
