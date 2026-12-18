"""Bagian F: preprocessing teks transkrip rapat (bahasa Indonesia lisan).

Pipeline lengkap (tiap langkah bisa dimatikan lewat TextConfig untuk perbandingan varian):
  case folding -> hapus frasa sopan ("mohon izin", "izin pak") -> hapus token anonim, tanda baca & angka
  -> normalisasi kata tidak baku
  -> hapus kata pengisi lisan -> tokenisasi -> hapus stopword lisan (src/stopword_lisan.py)
  -> hapus stopword -> stemming (Sastrawi)
Stopword dihapus SEBELUM stemming dan tidak diulang sesudahnya, jadi "perizinan" -> "izin" tetap ada.
Ringkasan: pipeline ini (tanpa stemming) hanya dipakai menghitung kemiripan kalimat; yang ditampilkan kalimat asli.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from src.stopword_lisan import SEMUA_STOPWORD_LISAN, hapus_frasa_sopan, hapus_stopword_lisan

# ---------------------------------------------------------------- kamus kecil
# kata tidak baku / singkatan lisan -> bentuk baku
NORMALISASI = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak", "engga": "tidak",
    "ndak": "tidak", "nda": "tidak", "tak": "tidak", "tdk": "tidak", "udah": "sudah", "udh": "sudah",
    "sdh": "sudah", "dah": "sudah", "blm": "belum", "belom": "belum", "aja": "saja", "aj": "saja",
    "gimana": "bagaimana", "gmn": "bagaimana", "kalo": "kalau", "klo": "kalau", "karna": "karena",
    "krn": "karena", "emang": "memang", "memang": "memang", "bikin": "membuat", "sampe": "sampai",
    "trus": "terus", "terus": "terus", "yg": "yang", "dgn": "dengan", "utk": "untuk", "tuk": "untuk",
    "pake": "pakai", "kayak": "seperti", "kaya": "seperti", "gini": "begini",
    "nanya": "bertanya", "ngomong": "bicara", "ngasih": "memberi", "kasih": "kasih", "dapet": "dapat",
    "liat": "lihat", "tau": "tahu", "mau": "mau", "pengen": "ingin", "pingin": "ingin", "bener": "benar",
    "banget": "sekali", "aku": "saya", "gue": "saya", "gua": "saya", "kamu": "anda", "lu": "anda",
    "kita2": "kita", "temen": "teman", "temen2": "teman", "duit": "uang", "cuma": "hanya", "cuman": "hanya",
    "doang": "saja", "lagi": "lagi", "abis": "habis", "kmrn": "kemarin", "kemaren": "kemarin",
    "jg": "juga", "jgn": "jangan", "sm": "sama", "ama": "sama", "tp": "tetapi", "tapi": "tetapi",
    "dll": "dan lain lain", "dsb": "dan sebagainya", "pemprov": "pemerintah provinsi",
    "ijin": "izin", "idzin": "izin", "perijinan": "perizinan", "ijinnya": "izinnya", "berijin": "berizin",
    "diijinkan": "diizinkan", "mengijinkan": "mengizinkan",
    "pemkab": "pemerintah kabupaten", "pemkot": "pemerintah kota", "apbd": "apbd", "opd": "opd",
}

# kata pengisi lisan khas rapat; frasa banyak kata diproses lebih dulu
PENGISI = [
    "apa namanya", "apa itu namanya", "apa ya", "ya kan", "gitu ya", "begitu ya", "kan begitu",
    "eh", "ehm", "ee", "eee", "eeh", "em", "emm", "hmm", "hm", "anu", "nah", "kan", "sih", "dong",
    "deh", "lah", "toh", "yah", "ya", "gitu", "oke", "ok", "okay", "nggih", "seperti itu",
]

# stopword tambahan khas rapat (salam, sapaan, basa-basi) di luar daftar Sastrawi
STOPWORD_RAPAT = {
    "terima", "kasih", "bapak", "ibu", "pak", "bu", "saudara", "saudari", "om", "swastiastu", "santi",
    "shanti", "assalamualaikum", "warahmatullahi", "wabarakatuh", "wr", "wb", "salam", "sejahtera",
    "rahayu", "selamat", "pagi", "siang", "sore", "malam", "mohon", "silakan", "silahkan",
    "baik", "nanti", "tadi", "kemudian", "jadi", "memang", "saja", "sudah", "kami", "kita", "saya",
    "anda", "beliau", "mereka", "ini", "itu", "tersebut", "hal", "begitu", "begini", "seperti",
    "kemarin", "hari", "sekali", "lagi", "juga", "sama", "terus", "tetapi", "nah", "ya", "oke",
    "pimpinan", "rapat", "hadirin", "sekalian", "yang", "kalau", "karena", "bisa", "ada", "tidak",
    "mau", "harus", "akan", "sangat", "banyak", "lebih", "satu", "dua", "tiga",
}


@dataclass
class TextConfig:
    normalisasi: bool = True
    hapus_pengisi: bool = True
    stopword: bool = True
    stemming: bool = True
    min_len: int = 2               # buang token lebih pendek dari ini
    stopword_lisan: bool = True    # buang itu, ya, kan, pak, "mohon izin", ... (src/stopword_lisan.py)


# ---------------------------------------------------------------- objek Sastrawi (dibuat sekali)
@lru_cache(maxsize=1)
def _stopwords() -> frozenset:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    return frozenset(StopWordRemoverFactory().get_stop_words()) | STOPWORD_RAPAT


def get_stopwords() -> set:
    """Stopword Sastrawi + khas rapat + lisan (dipakai oleh YAKE)."""
    return set(_stopwords() | SEMUA_STOPWORD_LISAN)


@lru_cache(maxsize=1)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=200_000)
def stem_word(word: str) -> str:
    """Stemming per kata dengan cache: kata yang sama tidak di-stem dua kali (Sastrawi lambat)."""
    return _stemmer().stem(word)


_POLA_PENGISI = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in sorted(PENGISI, key=len, reverse=True)) + r")\b",
                           flags=re.I)


# ---------------------------------------------------------------- langkah-langkah
def case_fold(text: str) -> str:
    return text.lower()


def remove_punct_numbers(text: str) -> str:
    text = re.sub(r"\[[a-z]+\]", " ", text, flags=re.I)        # token anonim [NAMA], [NOHP], ...
    text = re.sub(r"[^a-z\s]", " ", text)                       # tanda baca & angka
    return re.sub(r"\s+", " ", text).strip()


def normalize_words(text: str) -> str:
    return " ".join(NORMALISASI.get(w, w) for w in text.split())


def remove_fillers(text: str) -> str:
    return re.sub(r"\s+", " ", _POLA_PENGISI.sub(" ", text)).strip()


def count_fillers(text: str) -> int:
    return len(_POLA_PENGISI.findall(text.lower()))


def tokenize(text: str) -> list[str]:
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    sw = _stopwords()
    return [t for t in tokens if t not in sw]


def clean_tokens(text: str, cfg: TextConfig = TextConfig(), stopword_tambahan: frozenset = frozenset(),
                 kecuali_stem: frozenset = frozenset()) -> list[str]:
    """Pipeline lengkap -> daftar token bersih.

    stopword_tambahan: dibuang sebelum DAN sesudah stemming (dipakai topic modeling, src/stopword_topik.py).
    kecuali_stem: kata yang tidak di-stem. Keduanya kosong secara bawaan, jadi varian F.3 tidak berubah."""
    t = case_fold(text)
    if cfg.stopword_lisan:
        t = hapus_frasa_sopan(t)      # sebelum tanda baca dihapus, lihat stopword_lisan.py
    t = remove_punct_numbers(t)
    if cfg.normalisasi:
        t = normalize_words(t)
    if cfg.hapus_pengisi:
        t = remove_fillers(t)
    tokens = [w for w in tokenize(t) if len(w) >= cfg.min_len]
    if cfg.stopword_lisan:
        tokens = hapus_stopword_lisan(tokens)
    if cfg.stopword:
        tokens = remove_stopwords(tokens)
    if stopword_tambahan:
        tokens = [w for w in tokens if w not in stopword_tambahan]
    if cfg.stemming:
        # catatan: stopword TIDAK dihapus lagi setelah stemming, karena kata bermakna bisa ber-stem
        # menjadi stopword (mis. "perbaikan" -> "baik") dan akan ikut hilang.
        tokens = [w if w in kecuali_stem else stem_word(w) for w in tokens]
        if stopword_tambahan:
            tokens = [w for w in tokens if w not in stopword_tambahan]
    return [w for w in tokens if len(w) >= cfg.min_len]


def clean_text(text: str, cfg: TextConfig = TextConfig()) -> str:
    return " ".join(clean_tokens(text, cfg))


def light_clean(text: str) -> str:
    """Pembersihan ringan untuk teks yang DIBACA manusia (ringkasan/notulen):
    huruf besar & tanda baca dipertahankan, hanya kata pengisi dan spasi yang dirapikan."""
    t = _POLA_PENGISI.sub("", text)
    t = re.sub(r"\s+([,.?!])", r"\1", t)
    t = re.sub(r"([,.?!])(\s*[,.?!])+", r"\1", t)
    t = re.sub(r"^[\s,.]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:1].upper() + t[1:] if t else t


def summary_text(text: str) -> str:
    """Kalimat asli tanpa token anonim ([NAMA], [NOHP], ...): input TextRank-embedding dan filter kandidat."""
    return re.sub(r"\s+", " ", re.sub(r"\[[A-Z]+\]", " ", text)).strip()


def similarity_text(text: str) -> str:
    """Teks untuk MENGHITUNG kemiripan antarkalimat di TextRank-TFIDF: stopword lisan + umum dibuang, tanpa stemming.
    Tidak pernah ditampilkan; ringkasan selalu berisi kalimat asli."""
    return clean_text(text, TextConfig(stemming=False))


# ---------------------------------------------------------------- statistik sebelum-sesudah
def corpus_stats(token_lists: list[list[str]], label: str) -> dict:
    semua = [w for toks in token_lists for w in toks]
    n_pengisi = sum(count_fillers(" ".join(toks)) for toks in token_lists)
    return {"versi": label, "jumlah_dokumen": len(token_lists), "jumlah_token": len(semua),
            "ukuran_vocabulary": len(set(semua)),
            "rata2_token_per_dokumen": round(len(semua) / max(len(token_lists), 1), 1),
            "rasio_kata_pengisi": round(n_pengisi / max(len(semua), 1), 4),
            "rasio_stopword_lisan": round(sum(w in SEMUA_STOPWORD_LISAN for w in semua) / max(len(semua), 1), 4)}


def top_words(token_lists: list[list[str]], k: int = 10) -> list[tuple[str, int]]:
    return Counter(w for toks in token_lists for w in toks).most_common(k)


# ---------------------------------------------------------------- segmentasi
def _akhir_kalimat(seg: dict) -> bool:
    return seg["text"].strip().endswith((".", "?", "!"))


def merge_segments(segments: list[dict], target_sec: float = 30, max_sec: float = 50,
                   min_sec: float = 10) -> list[dict]:
    """Gabungkan segmen Whisper (biasanya 2–10 detik) menjadi unit analisis ±target_sec.

    Pemotongan SELALU di batas segmen Whisper (tidak pernah di tengah segmen), dengan aturan:
      1. Unit ditutup begitu durasinya >= target_sec DAN segmen terakhir berakhir dengan . ? atau !
      2. Kalau sampai max_sec belum ada akhir kalimat setelah target, unit dipotong di akhir kalimat
         TERAKHIR di dalamnya (asal unit sudah >= min_sec); sisanya pindah ke unit berikutnya.
      3. Hanya kalau sama sekali tidak ada akhir kalimat, unit dipotong di batas segmen terakhir.
    Sisa di akhir rekaman yang < min_sec digabung ke unit sebelumnya.
    Setiap unit diberi penanda `potong_di_akhir_kalimat` untuk dilaporkan di notebook.
    """
    units, cur = [], []

    def tutup(bagian: list[dict]):
        units.append({"start": bagian[0]["start"], "end": bagian[-1]["end"],
                      "text": " ".join(s["text"].strip() for s in bagian).strip(),
                      "potong_di_akhir_kalimat": _akhir_kalimat(bagian[-1])})

    for s in segments:
        cur.append(s)
        dur = cur[-1]["end"] - cur[0]["start"]
        if dur >= target_sec and _akhir_kalimat(s):                       # aturan 1
            tutup(cur)
            cur = []
        elif dur >= max_sec:
            j = next((k for k in range(len(cur) - 2, -1, -1)                # aturan 2: cari mundur
                      if _akhir_kalimat(cur[k]) and cur[k]["end"] - cur[0]["start"] >= min_sec), None)
            if j is None:                                                   # aturan 3
                tutup(cur)
                cur = []
            else:
                tutup(cur[:j + 1])
                cur = cur[j + 1:]
    if cur:
        if units and cur[-1]["end"] - cur[0]["start"] < min_sec:
            units[-1]["end"] = cur[-1]["end"]
            units[-1]["text"] += " " + " ".join(s["text"].strip() for s in cur)
            units[-1]["potong_di_akhir_kalimat"] = _akhir_kalimat(cur[-1])
        else:
            tutup(cur)
    return units


def sentence_units(segments: list[dict], min_words: int = 6) -> list[dict]:
    """Unit kalimat untuk ringkasan: segmen Whisper, tetapi segmen pendek (< min_words kata)
    digabung ke segmen berikutnya supaya tidak ada 'kalimat' sepotong."""
    hasil, buf = [], None
    for s in segments:
        teks = s["text"].strip()
        if not teks:
            continue
        if buf is None:
            buf = {"start": s["start"], "end": s["end"], "text": teks}
        else:
            buf["end"], buf["text"] = s["end"], buf["text"] + " " + teks
        if len(buf["text"].split()) >= min_words:
            hasil.append(buf)
            buf = None
    if buf:
        if hasil:
            hasil[-1]["end"], hasil[-1]["text"] = buf["end"], hasil[-1]["text"] + " " + buf["text"]
        else:
            hasil.append(buf)
    return hasil
