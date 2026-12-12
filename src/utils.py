"""Fungsi kecil yang dipakai di banyak bagian: seed, timer, simpan grafik/tabel, format waktu, baca CSV."""
from __future__ import annotations

import os
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd


def set_seed(seed: int = 42) -> None:
    """Kunci seed random, numpy, dan torch (kalau terpasang) supaya hasil bisa diulang."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- waktu komputasi
WAKTU_KOMPUTASI: list[dict] = []   # dikumpulkan dari semua bagian, diekspor di Bagian L


@contextmanager
def timer(nama: str, catat: bool = True, **info):
    """Ukur lama sebuah langkah. Pemakaian:  with timer("LDA k=5"): ...

    Hasil (detik) disimpan ke WAKTU_KOMPUTASI supaya bisa ditabelkan.
    """
    t0 = time.perf_counter()
    hasil = {"langkah": nama, **info}
    try:
        yield hasil
    finally:
        hasil["detik"] = round(time.perf_counter() - t0, 3)
        if catat:
            WAKTU_KOMPUTASI.append(hasil)
        print(f"[waktu] {nama}: {hasil['detik']:.2f} s")


# ---------------------------------------------------------------- simpan output
def save_fig(fig, nama: str, folder: Path, dpi: int = 150) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{nama}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def save_table(df: pd.DataFrame, nama: str, folder: Path, index: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{nama}.csv"
    df.to_csv(path, index=index, encoding="utf-8-sig")   # utf-8-sig: aman dibuka di Excel
    return path


# ---------------------------------------------------------------- CSV & waktu
def read_csv_flexible(path: Path) -> pd.DataFrame:
    """Baca CSV yang mungkin sudah disimpan ulang oleh Excel (pemisah , atau ;, BOM, dll.).

    Semua kolom dibaca sebagai teks supaya '00:05:00' atau 'R01' tidak diubah tipenya.
    """
    df = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig",
                     keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    return df.apply(lambda s: s.str.strip())


def baris_cadangan(catatan: str) -> bool:
    """True kalau bagian pertama kolom catatan = "cadangan" ("cadangan | tata_ruang | ..."): video cadangan
    dicatat di sources.csv tetapi tidak diunduh dan tidak dipakai di notebook."""
    return str(catatan or "").split("|")[0].strip().lower() == "cadangan"


def parse_waktu(nilai) -> float | None:
    """Ubah 'hh:mm:ss', 'mm:ss', 'h:mm:ss.f', atau angka detik menjadi detik (float).

    Kosong -> None. Format Excel seperti '0:05:00' juga diterima.
    """
    if nilai is None:
        return None
    s = str(nilai).strip()
    if s == "" or s.lower() in {"nan", "none", "-"}:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    bagian = s.split(":")
    if not 2 <= len(bagian) <= 3 or not all(re.fullmatch(r"\d+(\.\d+)?", b) for b in bagian):
        raise ValueError(f"Format waktu tidak dikenali: {nilai!r} (pakai hh:mm:ss)")
    detik = 0.0
    for b in bagian:
        detik = detik * 60 + float(b)
    return detik


def format_waktu(detik: float) -> str:
    detik = int(round(detik))
    return f"{detik // 3600:02d}:{detik % 3600 // 60:02d}:{detik % 60:02d}"


def find_root(start: Path | None = None) -> Path:
    """Cari folder root proyek (yang berisi src/ dan requirements.txt) dari folder kerja ke atas."""
    p = (start or Path.cwd()).resolve()
    for kandidat in [p, *p.parents]:
        if (kandidat / "src").is_dir() and (kandidat / "requirements.txt").exists():
            return kandidat
    return p
