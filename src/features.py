"""Bagian G: ekstraksi fitur (TF-IDF, sentence embedding) dan kata kunci (TF-IDF, YAKE, KeyBERT)."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# kata yang muncul di > 50% potongan teks dibuang dari kosakata TF-IDF (terlalu umum untuk membedakan topik)
TFIDF_MAX_DF = 0.5
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ---------------------------------------------------------------- TF-IDF
def build_tfidf(docs: list[str], ngram_range=(1, 2), min_df: int = 2, max_df: float = TFIDF_MAX_DF,
                max_features: int | None = 20000) -> tuple[TfidfVectorizer, "np.ndarray"]:
    """Teks yang masuk sudah bersih (Bagian F), jadi vectorizer hanya memecah spasi."""
    vec = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=max_df, max_features=max_features,
                          token_pattern=r"(?u)\b\w\w+\b", sublinear_tf=True)
    X = vec.fit_transform(docs)
    return vec, X


def top_terms_per_group(X, vectorizer: TfidfVectorizer, groups: list[str], k: int = 10) -> pd.DataFrame:
    """Rata-rata bobot TF-IDF per grup (mis. per rapat), ambil k term tertinggi."""
    terms = vectorizer.get_feature_names_out()
    groups = np.asarray(groups)
    baris = []
    for g in pd.unique(groups):
        rata = np.asarray(X[groups == g].mean(axis=0)).ravel()
        for rank, j in enumerate(rata.argsort()[::-1][:k], 1):
            baris.append({"grup": g, "rank": rank, "term": terms[j], "bobot": round(float(rata[j]), 4)})
    return pd.DataFrame(baris)


# ---------------------------------------------------------------- sentence embedding
_MODEL_CACHE: dict = {}


def get_embedder(model_name: str = EMBED_MODEL):
    """Muat SentenceTransformer sekali saja per sesi (CPU)."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


def _chunks(text: str, chunk_words: int) -> list[str]:
    w = text.split()
    return [" ".join(w[i:i + chunk_words]) for i in range(0, len(w), chunk_words)] or [""]


def embed_texts(texts: list[str], cache_dir: Path, model_name: str = EMBED_MODEL,
                batch_size: int = 32, prefix: str = "emb", chunk_words: int = 80,
                show_progress: bool = False) -> np.ndarray:
    """Embedding dengan cache .npy. Nama file memuat hash isi teks + nama model,
    jadi kalau teks berubah, embedding dihitung ulang otomatis.

    Model MiniLM hanya membaca 128 token pertama. Teks yang lebih panjang dari chunk_words kata
    dipecah, tiap potongan di-embed, lalu dirata-rata (dan dinormalisasi ulang)."""
    h = hashlib.sha1(("\n".join(texts) + model_name + str(chunk_words)).encode("utf-8")).hexdigest()[:10]
    path = cache_dir / f"{prefix}_{model_name.split('/')[-1]}_{h}.npy"
    if path.exists():
        return np.load(path)
    potongan, pemilik = [], []
    for i, t in enumerate(texts):
        for c in _chunks(t, chunk_words):
            potongan.append(c)
            pemilik.append(i)
    E = get_embedder(model_name).encode(potongan, batch_size=batch_size, show_progress_bar=show_progress,
                                        normalize_embeddings=True, convert_to_numpy=True)
    pemilik = np.asarray(pemilik)
    emb = np.vstack([E[pemilik == i].mean(axis=0) for i in range(len(texts))])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


# ---------------------------------------------------------------- kata kunci per rapat
def keywords_tfidf(meeting_docs: dict[str, str], k: int = 10, ngram_range=(1, 2)) -> dict[str, list[str]]:
    """Satu rapat = satu dokumen. IDF dihitung antar-rapat, jadi kata khas tiap rapat yang naik."""
    ids = list(meeting_docs)
    vec = TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=True, max_df=0.85 if len(ids) > 3 else 1.0)
    X = vec.fit_transform([meeting_docs[i] for i in ids])
    terms = vec.get_feature_names_out()
    hasil = {}
    for r, i in enumerate(ids):
        row = X[r].toarray().ravel()
        hasil[i] = [terms[j] for j in row.argsort()[::-1][:k] if row[j] > 0]
    return hasil


def keywords_yake(text: str, k: int = 10, stopwords: set | None = None, n: int = 2) -> list[str]:
    """YAKE: statistik dalam satu dokumen (posisi, frekuensi, sebaran) — tanpa model/korpus."""
    import yake
    ext = yake.KeywordExtractor(lan="id", n=n, top=k, dedup_lim=0.7, stopwords=stopwords)
    return [kw.lower() for kw, _ in ext.extract_keywords(text)]


def candidate_phrases(text: str, max_cand: int = 300) -> list[str]:
    """Unigram & bigram paling sering dari teks bersih (kandidat kata kunci KeyBERT)."""
    toks = text.split()
    c = Counter(toks) + Counter(" ".join(p) for p in zip(toks, toks[1:]))
    return [w for w, _ in c.most_common(max_cand)]


def keywords_keybert(text: str, doc_embedding: np.ndarray, k: int = 10, model_name: str = EMBED_MODEL,
                     diversity: float = 0.5) -> list[str]:
    """KeyBERT: kandidat frasa yang embedding-nya paling mirip dengan embedding rapat.

    Embedding rapat = rata-rata embedding segmennya (bukan embedding teks penuh, karena model
    hanya membaca ±128 token pertama). MMR dipakai agar kata kunci tidak saling mirip."""
    from keybert import KeyBERT
    kw = KeyBERT(model=get_embedder(model_name))
    cands = candidate_phrases(text)
    if not cands:
        return []
    hasil = kw.extract_keywords(text, candidates=cands, keyphrase_ngram_range=(1, 2), stop_words=None,
                                top_n=k, use_mmr=True, diversity=diversity,
                                doc_embeddings=doc_embedding.reshape(1, -1))
    return [w for w, _ in hasil]
