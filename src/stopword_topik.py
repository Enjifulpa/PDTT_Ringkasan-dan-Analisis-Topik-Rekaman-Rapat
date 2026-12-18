"""Stopword domain rapat KHUSUS topic modeling (Bagian H).

Kata-kata ini sering muncul di hampir semua rapat (sapaan, struktur DPR, kata prosedural, presentasi) sehingga
topik LDA/NMF/BERTopic terisi kata yang tidak menunjukkan pokok bahasan (mis. "slide", "komisi", "laku").
Daftar ini TIDAK dipakai untuk klasifikasi (Bagian I) supaya hasil klasifikasi tidak berubah.

Kata dibuang dua kali: sebelum stemming (bentuk asli, mis. "selanjutnya", "pimpinan") dan sesudah stemming
(bentuk dasar, mis. "berlaku" -> "laku", "terkait" -> "kait", "dimasukkan" -> "masuk").
"""
from __future__ import annotations

from src import preprocess as pp

STOPWORD_TOPIK = frozenset({
    # presentasi
    "slide", "halaman", "lanjut", "selanjutnya", "next",
    # struktur rapat DPR
    "komisi", "dpr", "ri", "ketua", "wakil", "anggota", "pimpinan", "hadir", "pt",
    # kata prosedural / lisan (bentuk dasar hasil stemming)
    "laku", "kait", "masuk", "dulu", "mungkin", "makanya", "sampai", "kira",
    # sapaan dan ucapan
    "bapak", "ibu", "terima", "kasih",
})

# Kata yang tidak di-stem untuk topic modeling: Sastrawi mengubah "bali" menjadi "bal".
PENGECUALIAN_STEM_TOPIK = frozenset({"bali"})


def token_topik(text: str, cfg: pp.TextConfig = pp.TextConfig()) -> list[str]:
    """Token untuk topic modeling: pipeline preprocessing yang sama dengan varian `cfg`, ditambah
    STOPWORD_TOPIK dan PENGECUALIAN_STEM_TOPIK."""
    return pp.clean_tokens(text, cfg, stopword_tambahan=STOPWORD_TOPIK, kecuali_stem=PENGECUALIAN_STEM_TOPIK)


def teks_topik(text: str, cfg: pp.TextConfig = pp.TextConfig()) -> str:
    return " ".join(token_topik(text, cfg))
