import csv
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from features import tfidf_transform, zero_metadata

ARTIFACTS = os.path.join(os.path.dirname(__file__), "..", "artifacts")
EXPERIMENT_LOG = os.path.join(ARTIFACTS, "experiment_log.csv")


def _load(name: str):
    return joblib.load(os.path.join(ARTIFACTS, name))


def _metrics(name: str, y_true, y_pred, y_prob) -> dict:
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred, target_names=["no_hesitation", "hesitation"]))

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"  Confusion matrix  TN={tn}  FP={fp}  FN={fn}  TP={tp}")

    roc = roc_auc_score(y_true, y_prob)
    pr  = average_precision_score(y_true, y_prob)
    print(f"  ROC-AUC : {roc:.4f}")
    print(f"  PR-AUC  : {pr:.4f}")

    return {"model": name, "roc_auc": roc, "pr_auc": pr,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def _feature_importance(model, vec: object, n: int = 20) -> None:
    feature_names = vec.get_feature_names_out()
    # binary LR stores coefs in shape (1, n_features) or (2, n_features) depending on solver
    coefs = model.coef_[0] if model.coef_.shape[0] == 1 else model.coef_[1]
    top_pos_idx = coefs.argsort()[-n:][::-1]
    top_neg_idx = coefs.argsort()[:n]

    print(f"\n  --- M1 Feature Importance: top {n} tokens → hesitation ---")
    for i in top_pos_idx:
        print(f"    +{coefs[i]:.3f}  {feature_names[i]}")

    print(f"\n  --- M1 Feature Importance: top {n} tokens → no_hesitation ---")
    for i in top_neg_idx:
        print(f"    {coefs[i]:.3f}  {feature_names[i]}")


def _log_experiment(results: list[dict]) -> None:
    fieldnames = ["model", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn"]
    file_exists = os.path.isfile(EXPERIMENT_LOG)
    with open(EXPERIMENT_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in fieldnames})
    print(f"\n[experiment_log] Results appended → {EXPERIMENT_LOG}")


def _error_analysis(name: str, texts, y_true, y_pred, n: int = 5) -> None:
    df = pd.DataFrame({"text": texts, "true": y_true, "pred": y_pred})

    fps = df[(df["true"] == 0) & (df["pred"] == 1)].head(n)
    fns = df[(df["true"] == 1) & (df["pred"] == 0)].head(n)

    print(f"\n  --- {name}: False Positives (predicted hesitation, actually not) ---")
    for _, row in fps.iterrows():
        print(f"    > {row['text'][:100]}")

    print(f"\n  --- {name}: False Negatives (missed hesitation) ---")
    for _, row in fns.iterrows():
        print(f"    > {row['text'][:100]}")


def main():
    val_df     = pd.read_csv(os.path.join(ARTIFACTS, "val_df.csv"))
    y_true     = val_df["label"].values
    texts      = val_df["text"].tolist()

    vec         = _load("tfidf_vectorizer.joblib")
    meta        = zero_metadata(len(val_df))
    X_val_tfidf = tfidf_transform(vec, texts, meta)

    val_emb_raw = _load("val_embeddings.joblib")
    val_emb     = np.hstack([val_emb_raw, meta])

    results = []

    m1 = _load("model_lr.joblib")
    y_prob_m1 = m1.predict_proba(X_val_tfidf)[:, 1]
    y_pred_m1 = (y_prob_m1 >= 0.5).astype(int)
    results.append(_metrics("M1: LogReg + TF-IDF", y_true, y_pred_m1, y_prob_m1))
    _error_analysis("M1", texts, y_true, y_pred_m1)
    _feature_importance(m1, vec)

    m2 = _load("model_svc.joblib")
    y_prob_m2 = m2.predict_proba(X_val_tfidf)[:, 1]
    y_pred_m2 = (y_prob_m2 >= 0.5).astype(int)
    results.append(_metrics("M2: LinearSVC + TF-IDF", y_true, y_pred_m2, y_prob_m2))
    _error_analysis("M2", texts, y_true, y_pred_m2)

    m3 = _load("model_lr_emb.joblib")
    y_prob_m3 = m3.predict_proba(val_emb)[:, 1]

    y_pred_m3 = (y_prob_m3 >= 0.5).astype(int)
    results.append(_metrics("M3: LogReg + MiniLM", y_true, y_pred_m3, y_prob_m3))
    _error_analysis("M3", texts, y_true, y_pred_m3)

    print("\n\n=== Summary ===")
    summary = pd.DataFrame(results)[["model", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn"]]
    print(summary.to_string(index=False))

    _log_experiment(results)


if __name__ == "__main__":
    main()
