import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from dataset import load_data, split, summary
from features import build_tfidf, tfidf_transform, embed, zero_metadata

ARTIFACTS = os.path.join(os.path.dirname(__file__), "..", "artifacts")
os.makedirs(ARTIFACTS, exist_ok=True)


def _save(obj, name: str) -> None:
    path = os.path.join(ARTIFACTS, name)
    joblib.dump(obj, path)
    print(f"  saved → {path}")


def train_tfidf_models(train_df, vec):
    # GoEmotions has no call metadata — zeros ensure model is shaped to accept
    # these columns at inference. Weights activate once real call data is used.
    X_train = tfidf_transform(vec, train_df["text"].tolist(), zero_metadata(len(train_df)))
    y_train = train_df["label"].values

    lr = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced", random_state=42
    )
    lr.fit(X_train, y_train)
    _save(lr, "model_lr.joblib")
    print("  [M1] LogisticRegression trained.")

    # LinearSVC doesn't expose predict_proba natively, hence the calibration wrapper
    svc_base = LinearSVC(C=1.0, max_iter=2000, class_weight="balanced", random_state=42)
    svc = CalibratedClassifierCV(svc_base, cv=3)
    svc.fit(X_train, y_train)
    _save(svc, "model_svc.joblib")
    print("  [M2] LinearSVC (calibrated) trained.")

    return lr, svc


def train_embedding_model(train_df, embeddings):
    y_train = train_df["label"].values
    X = np.hstack([embeddings, zero_metadata(len(train_df))])
    lr_emb = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced", random_state=42
    )
    lr_emb.fit(X, y_train)
    _save(lr_emb, "model_lr_emb.joblib")
    print("  [M3] LogisticRegression + MiniLM embeddings trained.")
    return lr_emb


def main():
    print("=== Loading data ===")
    df = load_data()
    train_df, val_df = split(df)
    summary(train_df, "train")
    summary(val_df, "val")

    vec = build_tfidf(train_df["text"].tolist())
    _save(vec, "tfidf_vectorizer.joblib")
    print(f"vocab size: {len(vec.vocabulary_)}")

    train_tfidf_models(train_df, vec)

    print("encoding train embeddings...")
    train_embeddings = embed(train_df["text"].tolist())
    _save(train_embeddings, "train_embeddings.joblib")

    train_embedding_model(train_df, train_embeddings)

    print("encoding val embeddings...")
    val_embeddings = embed(val_df["text"].tolist())
    _save(val_embeddings, "val_embeddings.joblib")

    val_df.to_csv(os.path.join(ARTIFACTS, "val_df.csv"), index=False)
    print("done.")


if __name__ == "__main__":
    main()
