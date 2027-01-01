"""Uji metode ringkasan aplikasi: TextRank-TFIDF sebagai bawaan dan filter kalimat terpotong (tanpa MongoDB).

Jalankan dari folder proyek:  python -m pytest api/tests -q
"""
from __future__ import annotations

import json

import pytest

from api.db import ROOT
from src import summarize
from src.inference import METODE_RINGKASAN, pilih_metode_ringkasan

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")     # peringatan dari paket Sastrawi


def test_ringkasan_aplikasi_textrank_tfidf_tanpa_kalimat_terpotong():
    # 1) bawaan aplikasi = TextRank-TFIDF; embedding dan lead-N tetap bisa dipilih; nilai asing ditolak
    assert pilih_metode_ringkasan({}) == "textrank_tfidf"
    assert pilih_metode_ringkasan({"summary_method": "textrank_embedding"}) == "textrank_embedding"
    assert set(METODE_RINGKASAN) == {"textrank_tfidf", "textrank_embedding", "lead_n"}
    with pytest.raises(ValueError):
        pilih_metode_ringkasan({"summary_method": "acak"})
    cfg = ROOT / "models" / "pipeline_config.json"
    if cfg.exists():                                   # folder models/ tidak di-commit
        assert pilih_metode_ringkasan(json.loads(cfg.read_text(encoding="utf-8"))) == "textrank_tfidf"

    # 2) filter kalimat terpotong: kata terakhir kata sambung/preposisi -> bukan kandidat
    assert summarize.kalimat_terpotong("di Bali itu akan bisa diatasi baik di")
    assert summarize.kalimat_terpotong("Anggaran tahun ini dialokasikan untuk.")
    assert not summarize.kalimat_terpotong("Anggaran pendidikan naik dua puluh persen tahun depan.")

    kalimat = [
        "Dinas pendidikan mengusulkan tambahan anggaran untuk renovasi gedung sekolah dasar tahun depan.",
        "Renovasi gedung sekolah dasar itu mencakup atap ruang kelas dan toilet siswa yang",
        "Komisi meminta rincian anggaran renovasi gedung sekolah dasar sebelum rapat berikutnya.",
        "Terima kasih.",
        "Anggaran renovasi sekolah dasar akan dibahas lagi bersama dinas pendidikan dan bappeda.",
        "Pembahasan gedung sekolah dasar dan anggaran renovasi ini akan kami lanjutkan dengan",
    ]
    lama = summarize.saring_kandidat(kalimat)
    baru = summarize.saring_kandidat(kalimat, buang_terpotong=True)
    assert 3 not in lama and 3 not in baru                          # < 8 kata: dibuang oleh aturan lama juga
    assert {1, 5} <= set(lama) and not {1, 5} & set(baru)           # terpotong: hanya dibuang filter baru
    assert baru == [0, 2, 4]

    # 3) TextRank-TFIDF hanya memilih dari kandidat, urut sesuai kalimat asli
    idx = summarize.textrank_tfidf(kalimat, baru, 2)
    assert len(idx) == 2 and set(idx) <= set(baru) and idx == sorted(idx)
