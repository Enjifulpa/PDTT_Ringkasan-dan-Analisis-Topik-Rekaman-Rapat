"""Bagian H: topic modeling — LDA (gensim) + pemilihan k via coherence c_v, pembanding NMF & BERTopic."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- LDA
def build_dictionary(token_lists: list[list[str]], no_below: int = 3, no_above: float = 0.5):
    """Kamus gensim: buang kata yang muncul di < no_below dokumen atau > no_above porsi dokumen."""
    from gensim.corpora import Dictionary
    d = Dictionary(token_lists)
    d.filter_extremes(no_below=no_below, no_above=no_above)
    corpus = [d.doc2bow(t) for t in token_lists]
    return d, corpus


def coherence_cv(topics_words: list[list[str]], token_lists: list[list[str]], dictionary) -> float:
    """Coherence c_v untuk daftar kata topik (model apa pun), dihitung dengan cara yang sama
    supaya LDA, NMF, dan BERTopic bisa dibandingkan. processes=1 agar aman di Windows/Jupyter."""
    from gensim.models import CoherenceModel
    bersih = [[w for w in t if w in dictionary.token2id] for t in topics_words]
    bersih = [t for t in bersih if len(t) >= 2]
    if not bersih:
        return float("nan")
    cm = CoherenceModel(topics=bersih, texts=token_lists, dictionary=dictionary, coherence="c_v", processes=1)
    return float(cm.get_coherence())


def fit_lda(corpus, dictionary, k: int, seed: int = 42, passes: int = 10):
    from gensim.models import LdaModel
    return LdaModel(corpus=corpus, id2word=dictionary, num_topics=k, random_state=seed, passes=passes,
                    alpha="auto", eta="auto", iterations=200)


def lda_topic_words(model, topn: int = 10) -> list[list[str]]:
    return [[w for w, _ in model.show_topic(i, topn=topn)] for i in range(model.num_topics)]


def lda_search(token_lists, dictionary, corpus, k_values, seed: int = 42, passes: int = 10, topn: int = 10):
    """Latih LDA untuk tiap k, hitung coherence c_v. Return (tabel, {k: model})."""
    import time
    baris, models = [], {}
    for k in k_values:
        t0 = time.perf_counter()
        m = fit_lda(corpus, dictionary, k, seed, passes)
        cv = coherence_cv(lda_topic_words(m, topn), token_lists, dictionary)
        baris.append({"k": k, "coherence_cv": round(cv, 4), "waktu_detik": round(time.perf_counter() - t0, 2)})
        models[k] = m
        print(f"  k={k:2d}  c_v={cv:.4f}")
    return pd.DataFrame(baris), models


def lda_doc_topics(model, corpus) -> np.ndarray:
    """Matriks dokumen x topik (probabilitas)."""
    M = np.zeros((len(corpus), model.num_topics))
    for i, bow in enumerate(corpus):
        for t, p in model.get_document_topics(bow, minimum_probability=0.0):
            M[i, t] = p
    return M


# ---------------------------------------------------------------- NMF
def fit_nmf(docs: list[str], k: int, seed: int = 42, topn: int = 10, min_df: int = 3, max_df: float = 0.5):
    """NMF di atas TF-IDF unigram. Return (vectorizer, model, W dokumen-topik, kata per topik)."""
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(min_df=min_df, max_df=max_df, token_pattern=r"(?u)\b\w\w+\b", sublinear_tf=True)
    X = vec.fit_transform(docs)
    nmf = NMF(n_components=k, random_state=seed, init="nndsvda", max_iter=500)
    W = nmf.fit_transform(X)
    terms = vec.get_feature_names_out()
    words = [[terms[j] for j in comp.argsort()[::-1][:topn]] for comp in nmf.components_]
    return vec, nmf, W, words


# ---------------------------------------------------------------- BERTopic
def nmf_search(docs: list[str], token_lists, dictionary, k_values, seed: int = 42, topn: int = 10,
               min_df: int = 3, max_df: float = 0.5):
    """Latih NMF untuk tiap k, hitung coherence c_v dengan korpus & kamus yang sama dengan LDA.
    Return (tabel, {k: (vectorizer, model, W, kata per topik)})."""
    import time
    baris, hasil = [], {}
    for k in k_values:
        t0 = time.perf_counter()
        r = fit_nmf(docs, k, seed, topn, min_df, max_df)
        cv = coherence_cv(r[3], token_lists, dictionary)
        baris.append({"k": k, "coherence_cv": round(cv, 4), "waktu_detik": round(time.perf_counter() - t0, 2)})
        hasil[k] = r
    return pd.DataFrame(baris), hasil


def doc_topic_nmf(W: np.ndarray) -> np.ndarray:
    """Bobot NMF per dokumen dinormalisasi menjadi proporsi (baris berjumlah 1; dokumen tanpa bobot = 0)."""
    s = W.sum(axis=1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W, dtype=float), where=s > 0)


def doc_topic_onehot(labels: np.ndarray, topic_ids: list[int]) -> np.ndarray:
    """BERTopic memberi satu topik per dokumen: matriks one-hot (outlier -1 = baris nol)."""
    idx = {t: j for j, t in enumerate(topic_ids)}
    M = np.zeros((len(labels), len(topic_ids)))
    for i, t in enumerate(labels):
        if t in idx:
            M[i, idx[t]] = 1.0
    return M


def fit_bertopic(docs: list[str], embeddings: np.ndarray, seed: int = 42, min_topic_size: int = 8, topn: int = 10,
                 nr_topics: int | None = None):
    """BERTopic dengan embedding yang sudah dihitung (Bagian G): UMAP -> HDBSCAN -> c-TF-IDF.
    Topik -1 = outlier (dokumen yang tidak masuk klaster mana pun).
    nr_topics: kalau HDBSCAN menemukan lebih banyak klaster, topik digabung (reduce_topics) sampai tersisa
    nr_topics topik di luar outlier. Kalau klasternya lebih sedikit, jumlahnya tidak bisa dinaikkan."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed)
    hdb = HDBSCAN(min_cluster_size=min_topic_size, metric="euclidean", cluster_selection_method="eom",
                  prediction_data=True)
    vec = CountVectorizer(token_pattern=r"(?u)\b\w\w+\b", min_df=2)
    model = BERTopic(umap_model=umap_model, hdbscan_model=hdb, vectorizer_model=vec, top_n_words=topn,
                     calculate_probabilities=False, verbose=False)
    topics, _ = model.fit_transform(docs, embeddings)
    n_asli = len(set(topics) - {-1})
    if nr_topics and n_asli > nr_topics:
        model.reduce_topics(docs, nr_topics=nr_topics + (1 if -1 in set(topics) else 0))
        topics = model.topics_
    words ={t: [w for w, _ in model.get_topic(t)][:topn] for t in sorted(set(topics)) if t != -1}
    return model, np.asarray(topics), words


# ---------------------------------------------------------------- penamaan & tabel
def auto_topic_name(words: list[str], n: int = 3) -> str:
    """Nama draft otomatis dari kata teratas. Kelompok/peneliti wajib memverifikasi."""
    return " / ".join(words[:n])


def topic_table(words_per_topic: list[list[str]] | dict, nama: dict | None = None, model: str = "") -> pd.DataFrame:
    items = words_per_topic.items() if isinstance(words_per_topic, dict) else enumerate(words_per_topic)
    nama = nama or {}
    return pd.DataFrame([{"model": model, "topik": t, "nama_topik": nama.get(t, auto_topic_name(w)),
                          "kata_kunci": ", ".join(w)} for t, w in items])
