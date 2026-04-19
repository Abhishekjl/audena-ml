# both feature strategies append [call_duration_norm, is_english] so the model
# has a consistent input shape at inference. zeros used during training since
# GoEmotions doesn't carry call metadata.
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

TFIDF_PARAMS = dict(
    ngram_range=(1, 2),
    max_features=15_000,
    sublinear_tf=True,
    min_df=2,
)

EMBED_MODEL = "all-MiniLM-L6-v2"
META_DIM = 2  # [call_duration_norm, is_english]


def build_tfidf(train_texts: list[str]) -> TfidfVectorizer:
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    vec.fit(train_texts)
    return vec


def tfidf_transform(vec: TfidfVectorizer, texts: list[str],
                    meta: np.ndarray | None = None):
    X = vec.transform(texts)
    if meta is not None:
        X = hstack([X, csr_matrix(meta)])
    return X


def embed(texts: list[str], batch_size: int = 128) -> np.ndarray:
    model = SentenceTransformer(EMBED_MODEL)
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True)


def zero_metadata(n: int) -> np.ndarray:
    return np.zeros((n, META_DIM), dtype=np.float32)
