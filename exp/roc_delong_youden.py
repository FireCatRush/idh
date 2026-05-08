"""ROC analysis with paired DeLong tests, missing indicators, and Youden cutoffs."""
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
    def youden_cutoff(ground_truth, predictions):
        fpr, tpr, thresholds = roc_curve(ground_truth, predictions)
        youden_index = tpr - fpr
        optimal_idx = np.argmax(youden_index)

        optimal_threshold = thresholds[optimal_idx]
        optimal_sensitivity = tpr[optimal_idx]
        optimal_specificity = 1 - fpr[optimal_idx]
        optimal_youden = youden_index[optimal_idx]

        return optimal_threshold, optimal_sensitivity, optimal_specificity, optimal_youden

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


        opt_thresh, opt_sens, opt_spec, opt_youden = RocStats.youden_cutoff(ground_truth, predictions)
        print(opt_thresh, opt_sens, opt_spec, opt_youden)
        return auc_val, se, ci_lower, ci_upper, p_value_05, v10, v01, opt_thresh, opt_sens, opt_spec, opt_youden

    @classmethod
    def paired_test(cls, ground_truth, pred_a, pred_b):
        pred_a, flipped_a = cls.orient_scores(ground_truth, pred_a)
        pred_b, flipped_b = cls.orient_scores(ground_truth, pred_b)

        auc_a, se_a, ci_low_a, ci_up_a, p_05_a, v10_a, v01_a, th_a, sens_a, spec_a, youden_a = cls.auc_stats(ground_truth, pred_a)
        auc_b, se_b, ci_low_b, ci_up_b, p_05_b, v10_b, v01_b, th_b, sens_b, spec_b, youden_b = cls.auc_stats(ground_truth, pred_b)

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
            "a": {"auc": auc_a, "se": se_a, "ci_low": ci_low_a, "ci_up": ci_up_a, "p_05": p_05_a, "thresh": th_a, "sens": sens_a, "spec": spec_a, "youden": youden_a},
            "b": {"auc": auc_b, "se": se_b, "ci_low": ci_low_b, "ci_up": ci_up_b, "p_05": p_05_b, "thresh": th_b, "sens": sens_b, "spec": spec_b, "youden": youden_b},
            "diff_p_value": p_value_diff,
            "diff": diff
        }


class ScoreBuilder:
    @staticmethod
    def scores_from_cols(df, cols, y_true):
        X_df = df[cols].copy()

        if len(cols) > 1:
            for col in cols:

                if X_df[col].isnull().any():
                    missing_col_name = col + '_ismissing'
                    X_df[missing_col_name] = X_df[col].isnull().astype(int)
                    X_df[col] = X_df[col].fillna(X_df[col].median())

            model = LogisticRegression(solver='liblinear')
            model.fit(X_df.values, y_true)
            return model.predict_proba(X_df.values)[:, 1]
        else:

            return X_df.fillna(X_df.median()).values[:, 0]


class RocPlotter:
    @staticmethod
    def plot_roc(y_true, metrics_dict, title):
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        fpr_a, tpr_a, _ = roc_curve(y_true, metrics_dict["pred_a_adjusted"])
        fpr_b, tpr_b, _ = roc_curve(y_true, metrics_dict["pred_b_adjusted"])

        plt.figure(figsize=(7, 6))
        label_a = f'7T (AUC={metrics_dict["a"]["auc"]:.3f}, 95%CI {metrics_dict["a"]["ci_low"]:.3f}-{metrics_dict["a"]["ci_up"]:.3f})'
        label_b = f'3T (AUC={metrics_dict["b"]["auc"]:.3f}, 95%CI {metrics_dict["b"]["ci_low"]:.3f}-{metrics_dict["b"]["ci_up"]:.3f})'

        plt.plot(fpr_a, tpr_a, lw=2, label=label_a)
        plt.plot(fpr_b, tpr_b, lw=2, ls='--', label=label_b)
        plt.plot([0, 1], [0, 1], color='green', lw=1, ls=':')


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

        alt_path = 'data/野生vs突变 - 匿名(2).xlsx - Sheet1.csv'
        if os.path.exists(alt_path):
            df = pd.read_csv(alt_path)
        else:
            print(f"Error: file not found: {FILE_PATH}")
            return
    else:
        df = pd.read_excel(FILE_PATH)

    target_col = df.columns[0]

    test_groups = [

        {"display": "Bleeding Foci (<2mm)", "col_7t": ["7T2mm以下出血灶个数"], "col_3t": ["3T2mm以下出血灶个数"]},
        {"display": "ITSS Score (<2mm)", "col_7t": ["7T2mm以下ITSS评分"], "col_3t": ["3T2mm以下ITSS评分"]},


        {"display": "Bleeding (<2mm) + rCBV",
         "col_7t": ["7T2mm以下出血灶个数", "rCBV"],
         "col_3t": ["3T2mm以下出血灶个数", "rCBV"]},

        {"display": "ITSS Score (<2mm) + rCBV",
         "col_7t": ["7T2mm以下ITSS评分", "rCBV"],
         "col_3t": ["3T2mm以下ITSS评分", "rCBV"]},

        {"display": "area (>2mm) + rCBV",
        "col_7t": ["7T2mm以上出血灶单层面积（mm²）", "rCBV"],
        "col_3t": ["3T2mm以上出血灶单层面积（mm²）", "rCBV"]},
    ]

    print(f"\n{'='*130}")
    print(f"{'ROC Analysis & DeLong Test Results (with Missing Indicator Method & Youden Index)':^130}")
    print(f"{'='*130}")

    for group in test_groups:
        try:

            df_valid = df.copy()
            y_true_valid = (df_valid[target_col] == POS_CLASS).astype(int).values
            n_samples = len(df_valid)
            n_pos = np.sum(y_true_valid == 1)
            n_neg = np.sum(y_true_valid == 0)

            s7 = ScoreBuilder.scores_from_cols(df_valid, group['col_7t'], y_true_valid)
            s3 = ScoreBuilder.scores_from_cols(df_valid, group['col_3t'], y_true_valid)

            res = RocStats.paired_test(y_true_valid, s7, s3)

            print(f"\nIndicator / Model: {group['display']}")
            print(f"  [Sample Info] Valid N: {n_samples} (Pos: {n_pos}, Neg: {n_neg}) | Missing Handled via Indicator")
            print(f"  [Individual AUC (H0: AUC=0.5)]")

            m_a = res["a"]
            m_b = res["b"]
            dir_a = "Smaller is Pos" if res["flipped_a"] else "Larger is Pos"
            dir_b = "Smaller is Pos" if res["flipped_b"] else "Larger is Pos"


            header = f"  {'Device':<6} | {'AUC':<6} | {'Std.Error':<9} | {'95% CI':<15} | {'Cutoff (>x)':<12} | {'Sens(%)':<8} | {'Spec(%)':<8} | {'Youden':<7} | {'Direction'}"
            print(header)

            th_a_print = abs(m_a['thresh']) if res["flipped_a"] else m_a['thresh']
            th_b_print = abs(m_b['thresh']) if res["flipped_b"] else m_b['thresh']

            print(f"  {'7T':<6} | {m_a['auc']:.3f}  | {m_a['se']:.4f}    | {m_a['ci_low']:.3f}-{m_a['ci_up']:.3f} | > {th_a_print:<10.3f} | {m_a['sens']*100:<7.1f} | {m_a['spec']*100:<7.1f} | {m_a['youden']:.3f}   | {dir_a}")
            print(f"  {'3T':<6} | {m_b['auc']:.3f}  | {m_b['se']:.4f}    | {m_b['ci_low']:.3f}-{m_b['ci_up']:.3f} | > {th_b_print:<10.3f} | {m_b['sens']*100:<7.1f} | {m_b['spec']*100:<7.1f} | {m_b['youden']:.3f}   | {dir_b}")

            sig = "*" if res['diff_p_value'] < 0.05 else ""
            print(f"  [Pairwise Comparison (DeLong Test)]")
            print(f"  AUC Diff: {abs(res['diff']):.4f} | P-Value: {res['diff_p_value']:.4f} {sig}\n")
            print("-" * 130)

            RocPlotter.plot_roc(y_true_valid, res, group['display'])

        except KeyError as e:
            print(f"Error: missing column {e}")

if __name__ == "__main__":
    main()
