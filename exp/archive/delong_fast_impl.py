"""Fast DeLong test implementation for paired ROC AUC comparison."""
import pandas as pd
import numpy as np
import scipy.stats as st
from sklearn.metrics import roc_auc_score


def compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2

def fast_delong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov

def calc_p_value(aucs, sigma):
    l = np.array([[1, -1]])
    z = np.abs(np.diff(aucs)) / np.sqrt(np.dot(np.dot(l, sigma), l.T))
    z = z[0][0]
    pvalue = 2 * (1 - st.norm.cdf(z))
    return pvalue

def delong_roc_test(y_true, y_pred1, y_pred2):
    y_true = np.asarray(y_true)
    y_pred1 = np.asarray(y_pred1)
    y_pred2 = np.asarray(y_pred2)

    order = np.argsort(y_true)[::-1]
    y_pred1_sorted = y_pred1[order]
    y_pred2_sorted = y_pred2[order]

    label_1_count = np.sum(y_true == 1)

    predictions_sorted_transposed = np.vstack((y_pred1_sorted, y_pred2_sorted))
    aucs, delongcov = fast_delong(predictions_sorted_transposed, label_1_count)
    pvalue = calc_p_value(aucs, delongcov)

    return aucs[0], aucs[1], pvalue


if __name__ == "__main__":
    file_name = 'data/野生vs突变 - 匿名.xlsx'
    try:
        df = pd.read_excel(file_name)
    except UnicodeDecodeError:
        df = pd.read_excel(file_name)
    y_true = np.where(df['组别'] == 1, 1, 0)
    y_pred_7T = df['7T2mm以上出血灶单层面积（mm²）']
    y_pred_3T = df['3T2mm以上出血灶单层面积（mm²）']

    auc_7t_sk = roc_auc_score(y_true, y_pred_7T)
    auc_3t_sk = roc_auc_score(y_true, y_pred_3T)

    auc_7t, auc_3t, p_value = delong_roc_test(y_true, y_pred_7T, y_pred_3T)

    print("-"*20)
    print(f"(7T >2 mm hemorrhagic foci area) AUC : {auc_7t:.4f}")
    print(f"(3T >2 mm hemorrhagic foci area) AUC : {auc_3t:.4f}")
    print(f"Paired DeLong P value\t\t: {p_value:.4e} ({p_value:.5f})")

    alpha = 0.05
    if p_value < alpha:
        print(f"P < 0.05")
    else:
        print(f"P >= 0.05")
