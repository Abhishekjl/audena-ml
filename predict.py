# usage: python predict.py sample_input.json
#        python predict.py batch_input.json         <- list input triggers batch mode
#        MODEL_BACKEND=embedding python predict.py sample_input.json
#
# metadata weights (call_duration_sec, language) are zero until retrained on real call data.
import json
import sys
import os
import re
import numpy as np
import joblib
from scipy.sparse import hstack, csr_matrix

ARTIFACTS = os.path.join(os.path.dirname(__file__), "artifacts")
DEFAULT_BACKEND = os.getenv("MODEL_BACKEND", "tfidf")

SUPPORTED_LANGUAGES = {"en", "de", "fr", "es", "it", "nl", "pt"}


def _load_backend(backend: str):
    if backend == "tfidf":
        vec   = joblib.load(os.path.join(ARTIFACTS, "tfidf_vectorizer.joblib"))
        model = joblib.load(os.path.join(ARTIFACTS, "model_lr.joblib"))
        return ("tfidf", vec, model)
    else:
        from sentence_transformers import SentenceTransformer
        model   = joblib.load(os.path.join(ARTIFACTS, "model_lr_emb.joblib"))
        encoder = SentenceTransformer("all-MiniLM-L6-v2")
        return ("embedding", encoder, model)


def _clean(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _metadata_vector(call_duration_sec: float | None, language: str | None) -> np.ndarray:
    # cap at 600s to avoid outliers from very long calls
    duration_feat = min(float(call_duration_sec or 0), 600.0) / 600.0
    lang_feat = 1.0 if (language or "").lower() == "en" else 0.0
    return np.array([[duration_feat, lang_feat]], dtype=np.float32)


def _build_features(texts: list[str], meta_vecs: np.ndarray, artifacts):
    backend_type, encoder_or_vec, _ = artifacts
    if backend_type == "tfidf":
        X_text = encoder_or_vec.transform(texts)
        X_meta = csr_matrix(meta_vecs)
        return hstack([X_text, X_meta])
    else:
        X_text = encoder_or_vec.encode(texts, show_progress_bar=False)
        return np.hstack([X_text, meta_vecs])


def predict_batch(payloads: list[dict], backend: str = DEFAULT_BACKEND) -> list[dict]:
    artifacts = _load_backend(backend)
    _, _, model = artifacts

    texts     = [_clean(p.get("transcript", "")) for p in payloads]
    meta_vecs = np.vstack([
        _metadata_vector(p.get("call_duration_sec"), p.get("language"))
        for p in payloads
    ])

    X = _build_features(texts, meta_vecs, artifacts)
    probs = model.predict_proba(X)[:, 1]

    results = []
    for prob in probs:
        label = "hesitation_detected" if prob >= 0.5 else "no_hesitation"
        results.append({"prediction": label, "confidence": round(float(prob), 4)})
    return results


def predict(payload: dict, backend: str = DEFAULT_BACKEND) -> dict:
    return predict_batch([payload], backend=backend)[0]


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <json_file_or_json_string>")
        sys.exit(1)

    arg = sys.argv[1]
    if os.path.isfile(arg):
        with open(arg) as f:
            data = json.load(f)
    else:
        data = json.loads(arg)

    if isinstance(data, list):
        if not data:
            print(json.dumps([]))
            return
        for item in data:
            if not item.get("transcript"):
                print(json.dumps({"error": "each item must have a transcript field"}))
                sys.exit(1)
        results = predict_batch(data)
        print(json.dumps(results, indent=2))
    else:
        if not data.get("transcript"):
            print(json.dumps({"error": "transcript field is required"}))
            sys.exit(1)
        result = predict(data)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
