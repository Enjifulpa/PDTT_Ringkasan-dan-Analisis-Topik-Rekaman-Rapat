"""Bagian J: ringkasan ekstraktif (notulen) + evaluasi ROUGE.

Kalimat pendek/basa-basi disaring lebih dulu dengan aturan yang sama untuk semua metode (saring_kandidat).

Metode:
  - lead-N            : N kandidat pertama (baseline paling sederhana)
  - TextRank-TFIDF    : graf kalimat, bobot sisi = cosine similarity vektor TF-IDF dari teks yang sudah dibersihkan,
                        peringkat dengan PageRank
  - TextRank-embedding: sama, tetapi vektor kalimat = sentence embedding (menangkap kemiripan makna)
Kalimat terpilih selalu diurutkan kembali sesuai urutan asli supaya notulen runtut. Semua metode mengembalikan
INDEKS kalimat, sehingga yang ditampilkan selalu kalimat asli.

Aplikasi (src/inference.py) memakai TextRank-TFIDF, metode dengan ROUGE tertinggi di Bagian J, ditambah filter
kalimat terpotong. Notebook tetap memakai METODE_NOTULEN di sel konfigurasinya.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import preprocess
from src.stopword_lisan import porsi_basa_basi
from src.utils import format_waktu

MIN_KATA_KALIMAT = 8             # kalimat lebih pendek dari ini tidak menjadi kandidat ringkasan
MAKS_PORSI_BASA_BASI = 0.5       # begitu juga kalimat yang > 50% isinya kata lisan/basa-basi

# Kalimat yang berakhir dengan kata sambung/preposisi hampir pasti terpotong oleh segmentasi Whisper,
# mis. "di Bali itu akan bisa diatasi baik di". Dipakai aplikasi (buang_terpotong=True).
KATA_AKHIR_TERPOTONG = frozenset({"di", "ke", "dari", "dan", "yang", "untuk", "dengan", "baik", "itu"})


def kalimat_terpotong(kalimat: str) -> bool:
    """True kalau kata terakhir kalimat (tanpa tanda baca) adalah kata sambung/preposisi."""
    kata = [k.strip(".,;:!?\"'()[]…-–—").lower() for k in kalimat.split()]
    kata = [k for k in kata if k]
    return bool(kata) and kata[-1] in KATA_AKHIR_TERPOTONG


def saring_kandidat(sentences: list[str], min_kata: int = MIN_KATA_KALIMAT,
                    maks_basa_basi: float = MAKS_PORSI_BASA_BASI, buang_terpotong: bool = False) -> list[int]:
    """Indeks kalimat yang layak masuk ringkasan, dipakai SAMA oleh ketiga metode supaya perbandingannya adil.
    Token anonim tidak dihitung sebagai kata. Kalau tidak ada yang lolos, semua kalimat menjadi kandidat.

    buang_terpotong=True juga membuang kalimat yang tampak terpotong (kalimat_terpotong). Bawaannya False supaya
    hasil notebook (Bagian J, ROUGE) tetap sama dengan yang dilaporkan; aplikasi menyalakannya."""
    teks = [preprocess.summary_text(t) for t in sentences]
    lolos = [i for i, t in enumerate(teks) if len(t.split()) >= min_kata and porsi_basa_basi(t) <= maks_basa_basi]
    if buang_terpotong:
        utuh = [i for i in lolos if not kalimat_terpotong(sentences[i])]
        lolos = utuh or lolos                # semua tampak terpotong -> pakai aturan lama daripada kosong
    return lolos or list(range(len(sentences)))


def lead_n(kandidat: list[int], n: int) -> list[int]:
    """N kandidat pertama."""
    return kandidat[:n]


def textrank(vectors, n: int) -> list[int]:
    """Posisi n kalimat terpenting (urutan asli). vectors: matriks kalimat x fitur (dense/sparse)."""
    n_kal = vectors.shape[0]
    if n_kal <= n:
        return list(range(n_kal))
    sim = cosine_similarity(vectors)
    np.fill_diagonal(sim, 0)
    sim[sim < 0] = 0
    if sim.sum() == 0:                      # tidak ada kemiripan sama sekali -> N pertama
        return list(range(n))
    skor = nx.pagerank(nx.from_numpy_array(sim), weight="weight")
    terpilih = sorted(skor, key=skor.get, reverse=True)[:n]
    return sorted(terpilih)


def textrank_tfidf(sentences: list[str], kandidat: list[int], n: int) -> list[int]:
    """sentences = kalimat ASLI; kemiripan dihitung dari teks yang sudah dibersihkan (preprocess.similarity_text)."""
    try:
        X = TfidfVectorizer(token_pattern=r"(?u)\b\w\w+\b", sublinear_tf=True).fit_transform(
            [preprocess.similarity_text(sentences[i]) for i in kandidat])
    except ValueError:                      # semua kandidat kosong setelah dibersihkan
        return lead_n(kandidat, n)
    return [kandidat[j] for j in textrank(X, n)]


def textrank_embedding(embeddings: np.ndarray, kandidat: list[int], n: int) -> list[int]:
    """embeddings = satu baris per kalimat asli (semua kalimat, bukan hanya kandidat)."""
    return [kandidat[j] for j in textrank(np.asarray(embeddings)[kandidat], n)]


# ---------------------------------------------------------------- evaluasi
def rouge(reference: str, summary: str) -> dict:
    """ROUGE-1/2/L F1. Tanpa stemmer (stemmer bawaan rouge-score untuk bahasa Inggris)."""
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    s = sc.score(reference, summary)
    return {k: round(v.fmeasure, 4) for k, v in s.items()}


TEMPLATE_RINGKASAN = """# Ringkasan manual rapat {id_rapat} — untuk evaluasi ROUGE
# Judul: {judul}
# Petunjuk: tulis 5–10 poin pokok bahasan, keputusan, dan tindak lanjut rapat (±100–200 kata total),
# satu poin per baris, dengan kalimat sendiri. Jangan menyalin dari ringkasan otomatis.
# Nama orang tidak perlu ditulis (pakai jabatan). Baris yang diawali # diabaikan.
"""


def read_manual_summary(path) -> str | None:
    baris = [s.strip().lstrip("-•* ").strip() for s in path.read_text(encoding="utf-8-sig").splitlines()]
    teks = " ".join(b for b in baris if b and not b.startswith("#"))
    return teks or None


# ---------------------------------------------------------------- notulen
def format_notulen(meta: dict, topik: list[str], kata_kunci: list[str], kalimat: list[dict]) -> str:
    """Notulen markdown: judul, tanggal, sumber, topik utama, kata kunci, poin ringkasan bertimestamp."""
    baris = [f"## Notulen: {meta.get('judul') or meta.get('id_rapat')}",
             f"- **ID rapat:** {meta.get('id_rapat', '')}",
             f"- **Tanggal:** {meta.get('tanggal') or '-'}",
             f"- **Instansi/unit:** {meta.get('instansi_unit') or '-'}",
             f"- **Sumber:** {meta.get('sumber_url') or '-'}",
             f"- **Topik utama:** {', '.join(topik) if topik else '-'}",
             f"- **Kata kunci:** {', '.join(kata_kunci) if kata_kunci else '-'}",
             "", "**Ringkasan pokok pembahasan:**"]
    baris += [f"{i}. [{format_waktu(k['start'])}] {k['text']}" for i, k in enumerate(kalimat, 1)]
    return "\n".join(baris)
