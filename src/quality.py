"""Bagian D.5 & F: cek mutu transkrip dan pembersihan sebelum segmentasi.

Yang dideteksi di dalam satu rapat:
  1. teks berulang   : segmen yang mirip (>= 0,9) dengan segmen sebelumnya
  2. audio berulang  : cuplikan yang diputar ulang, lewat sidik jari audio Chromaprint (ffmpeg).
                       Perlu karena Whisper sering menuliskan audio yang SAMA dengan kata yang BERBEDA.
  3. loop halusinasi : frasa pendek yang sama >= 3 kali berturut-turut
  4. narasi berita   : penanda gaya berita yang MENGELOMPOK (satu penanda saja wajar muncul di rapat)

bersihkan_segmen() menghapus 2, 3, dan bagian panjang dari 1. Narasi hanya dilaporkan, tidak dihapus.
duplikat_potongan() membandingkan potongan +-30 detik antar-semua rapat sebelum split latih/uji.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

MIRIP_MIN = 0.9              # kemiripan teks minimal agar dianggap sama
KATA_MIN_ULANG = 5           # segmen lebih pendek ("Terima kasih, Pak") wajar berulang -> tidak dinilai
KATA_MIN_HAPUS = 15          # teks berulang baru dihapus kalau satu rangkaian >= 15 kata
JEDA_MIN_AUDIO = 15.0        # detik; jarak minimal antara cuplikan asli dan ulangannya
JENDELA_AUDIO = 8.0          # detik; panjang minimal cuplikan yang sama
BER_MAKS = 0.15              # proporsi bit sidik jari yang beda (audio sama: ~0,05; audio lain: ~0,5)
LOOP_MIN = 3                 # frasa >= 2 kata
LOOP_MIN_SATU_KATA = 4       # satu kata ("ya ya ya", "santi santi santi") wajar sampai 3 kali
NGRAM_POTONGAN = 5
PORSI_NGRAM_MIN = 0.5        # potongan duplikat juga bila >= 50% rangkaian 5 katanya ada di potongan lain


def normal(teks: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", teks.lower())).strip()


# ---------------------------------------------------------------- interval waktu
def gabung_interval(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    hasil: list[list[float]] = []
    for a, b in sorted(i for i in iv if i[1] > i[0]):
        if hasil and a <= hasil[-1][1]:
            hasil[-1][1] = max(hasil[-1][1], b)
        else:
            hasil.append([a, b])
    return [(a, b) for a, b in hasil]


def total_detik(iv: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in gabung_interval(iv))


def porsi_kena(start: float, end: float, iv: list[tuple[float, float]]) -> float:
    """Bagian dari [start, end] yang tertutup interval iv (0-1)."""
    kena = sum(max(0.0, min(end, b) - max(start, a)) for a, b in gabung_interval(iv))
    return kena / max(end - start, 1e-6)


# ---------------------------------------------------------------- 1. teks berulang
def teks_berulang(segs: list[dict], mirip_min: float = MIRIP_MIN) -> pd.DataFrame:
    """Segmen >= KATA_MIN_ULANG kata yang mirip dengan segmen sebelumnya di rapat yang sama.
    rangkaian = nomor kelompok segmen berurutan yang berulang dengan urutan yang sama."""
    n = [normal(s["text"]) for s in segs]
    ok = [i for i, t in enumerate(n) if len(t.split()) >= KATA_MIN_ULANG]
    baris, rangkaian = [], -1
    for k, i in enumerate(ok[1:], start=1):
        skor = [(fuzz.ratio(n[i], n[j]) / 100, j) for j in ok[:k]]
        s, j = max(skor)
        if s < mirip_min:
            continue
        sambung = baris and i - baris[-1]["i"] <= 3 and 0 < j - baris[-1]["j"] <= 3
        rangkaian += 0 if sambung else 1
        baris.append({"i": i, "j": j, "kemiripan": round(s, 3), "start": segs[i]["start"], "end": segs[i]["end"],
                      "start_asli": segs[j]["start"], "kata": len(n[i].split()), "rangkaian": rangkaian})
    return pd.DataFrame(baris, columns=["i", "j", "kemiripan", "start", "end", "start_asli", "kata", "rangkaian"])


# ---------------------------------------------------------------- 2. audio berulang
def sidik_audio(path: Path) -> np.ndarray:
    """Sidik jari Chromaprint mentah: satu bilangan 32 bit tiap +-0,124 detik."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "chromaprint", "-fp_format", "raw", "-"],
                       capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg chromaprint gagal untuk {path}: {r.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(r.stdout, dtype="<u4")


def audio_berulang(path: Path, durasi: float, ber_maks: float = BER_MAKS) -> list[dict]:
    """Cuplikan yang audionya sama dengan cuplikan sebelumnya di file yang sama.
    Return [{start, end, start_asli, ber}]; start-end = posisi ULANGAN (bukan yang asli)."""
    x = sidik_audio(path)
    dt = durasi / max(len(x), 1)
    w = int(JENDELA_AUDIO / dt)
    temuan = []
    for lag in range(int(JEDA_MIN_AUDIO / dt), len(x) - w):
        beda = np.bitwise_count(x[lag:] ^ x[:-lag])
        c = np.concatenate([[0], np.cumsum(beda, dtype=np.int64)])
        ber = (c[w:] - c[:-w]) / (32 * w)                       # rata-rata bergerak BER selama JENDELA_AUDIO
        j = np.flatnonzero(ber < ber_maks)
        for g in (np.split(j, np.flatnonzero(np.diff(j) > w) + 1) if len(j) else []):
            temuan.append({"start": (g[0] + lag) * dt, "end": (g[-1] + lag + w) * dt,
                           "start_asli": g[0] * dt, "ber": float(ber[g].min())})
    # lag yang bertetangga menangkap ulangan yang sama: simpan yang BER-nya terkecil
    hasil: list[dict] = []
    for t in sorted(temuan, key=lambda t: t["ber"]):
        geser = t["start"] - t["start_asli"]
        if not any(abs((h["start"] - h["start_asli"]) - geser) < 2 and t["start"] < h["end"] and t["end"] > h["start"]
                   for h in hasil):
            hasil.append(t)
    return [{k: round(v, 3 if k == "ber" else 1) for k, v in t.items()} for t in sorted(hasil, key=lambda t: t["start"])]


# ---------------------------------------------------------------- 3. loop halusinasi
def _kata_bertanda(segs: list[dict]) -> list[dict]:
    """Daftar kata seluruh rapat: kata normal, nomor segmen, posisi di segmen, perkiraan waktu."""
    hasil = []
    for i, s in enumerate(segs):
        kata = s["text"].split()
        langkah = (s["end"] - s["start"]) / max(len(kata), 1)
        for p, k in enumerate(kata):
            nk = re.sub(r"[^a-z0-9]", "", k.lower())
            if nk:
                hasil.append({"k": nk, "i": i, "p": p, "a": s["start"] + p * langkah,
                              "b": s["start"] + (p + 1) * langkah})
    return hasil


def loop_halusinasi(segs: list[dict]) -> list[dict]:
    """Dua bentuk loop:
      kata  : rangkaian 1-12 kata yang persis sama berturut-turut (bisa lintas segmen)
      frasa : segmen pendek (2-6 kata) yang sama >= 3 kali, boleh diselingi SATU segmen pendek yang
              masih berbagi kata dengannya ("Masa raka, Pak." / "Pak." / "Masa raka, Pak.")
    Tiap loop: start, end, kali, frasa, buang = {(segmen, posisi kata)} selain kemunculan pertama."""
    W = _kata_bertanda(segs)
    k = [w["k"] for w in W]
    loops, i = [], 0
    while i < len(k):
        terbaik = None
        for n in range(1, 13):
            pola, m = k[i:i + n], 1
            while len(pola) == n and k[i + m * n:i + (m + 1) * n] == pola:
                m += 1
            if m >= (LOOP_MIN_SATU_KATA if len(set(pola)) == 1 else LOOP_MIN) and (
                    terbaik is None or n * m > terbaik[0] * terbaik[1]):
                terbaik = (n, m)
        if terbaik is None:
            i += 1
            continue
        n, m = terbaik
        blok = W[i:i + n * m]
        loops.append({"start": blok[0]["a"], "end": blok[-1]["b"], "kali": m, "frasa": " ".join(k[i:i + n]),
                      "buang": {(w["i"], w["p"]) for w in blok[n:]}})
        i += n * m

    nt = [normal(s["text"]) for s in segs]
    i = 0
    while i < len(segs):
        kata = nt[i].split()
        if not 2 <= len(kata) <= 6:
            i += 1
            continue
        cocok, j, sela = [i], i + 1, 0
        while j < len(segs) and sela <= 1:
            if fuzz.ratio(nt[i], nt[j]) >= MIRIP_MIN * 100:
                cocok.append(j)
                sela = 0
            elif len(nt[j].split()) <= 4 and set(nt[j].split()) & set(kata):
                sela += 1
            else:
                break
            j += 1
        if len(cocok) >= LOOP_MIN:
            loops.append({"start": segs[i]["start"], "end": segs[cocok[-1]]["end"], "kali": len(cocok), "frasa": nt[i],
                          "buang": {(s, p) for s in range(i + 1, cocok[-1] + 1)
                                    for p in range(len(segs[s]["text"].split()))}})
            i = cocok[-1] + 1
        else:
            i += 1
    # loop yang sama bisa tertangkap kedua cara: gabungkan yang waktunya bertumpang tindih
    hasil: list[dict] = []
    for x in sorted(loops, key=lambda x: x["start"]):
        if hasil and x["start"] < hasil[-1]["end"]:
            h = hasil[-1]
            h["buang"] = h["buang"] | x["buang"]
            h["end"] = max(h["end"], x["end"])
            if x["kali"] > h["kali"]:
                h["kali"], h["frasa"] = x["kali"], x["frasa"]
        else:
            hasil.append(dict(x))
    return hasil


# ---------------------------------------------------------------- 4. narasi berita
_BULAN = "januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember"
# kuat = khas naskah berita; lemah = juga wajar diucapkan di rapat (hanya menambah hitungan)
PENANDA_KUAT = {
    "pemirsa": r"\bpemirsa\b", "digelar": r"\bdigelar\b", "turut hadir": r"\bturut hadir\b",
    "dipimpin langsung": r"\bdipimpin langsung\b", "pungkas": r"\bpungkas(?:nya)?\b",
    "kutipan -nya": r"\b(?:ujar|jelas|tutur|tegas|imbuh|ungkap|ucap|sambung|papar|terang)nya\b",
    "lebih lanjut ia": r"\blebih lanjut(?:nya)?,? (?:ia|dia)\b", "reporter": r"\b(?:reporter|liputan|dilansir)\b"}
PENANDA_LEMAH = {"tanggal lengkap": rf"\b\d{{1,2}}\s+(?:{_BULAN})\s+(?:tahun\s+)?\d{{4}}\b",
                 "mengatakan": r"\bmengatakan\b", "selain itu": r"\bselain itu\b"}


def penanda_narasi(segs: list[dict]) -> list[dict]:
    return [{"start": s["start"], "end": s["end"], "penanda": nama, "kuat": kuat}
            for s in segs for daftar, kuat in ((PENANDA_KUAT, True), (PENANDA_LEMAH, False))
            for nama, pola in daftar.items() if re.search(pola, s["text"], flags=re.I)]


def narasi_berita(segs: list[dict], jeda: float = 60.0, min_penanda: int = 3, min_jenis_kuat: int = 2) -> list[dict]:
    """Kelompok penanda berjarak <= jeda detik, berisi >= 3 penanda dengan >= 2 jenis penanda kuat."""
    kelompok: list[list[dict]] = []
    for p in penanda_narasi(segs):
        if kelompok and p["start"] - kelompok[-1][-1]["end"] <= jeda:
            kelompok[-1].append(p)
        else:
            kelompok.append([p])
    return [{"start": g[0]["start"], "end": max(p["end"] for p in g), "jumlah_penanda": len(g),
             "jenis": sorted({p["penanda"] for p in g})}
            for g in kelompok if len(g) >= min_penanda and len({p["penanda"] for p in g if p["kuat"]}) >= min_jenis_kuat]


# ---------------------------------------------------------------- laporan & pembersihan
def periksa_rapat(segs: list[dict], durasi: float, audio: Path | None = None) -> dict:
    """Semua pengecekan untuk satu rapat. Persentase = durasi yang terkena / durasi audio."""
    teks = teks_berulang(segs)
    aud = audio_berulang(audio, durasi) if audio else []
    loop, narasi = loop_halusinasi(segs), narasi_berita(segs)
    iv = {"teks": list(zip(teks["start"], teks["end"])), "audio": [(a["start"], a["end"]) for a in aud],
          "loop": [(x["start"], x["end"]) for x in loop], "narasi": [(x["start"], x["end"]) for x in narasi]}
    persen = {k: round(100 * total_detik(v) / durasi, 1) for k, v in iv.items()}
    persen["gabungan"] = round(100 * total_detik([x for v in iv.values() for x in v]) / durasi, 1)
    return {"persen": persen, "teks": teks, "audio": aud, "loop": loop, "narasi": narasi}


def bersihkan_segmen(segs: list[dict], audio_ulang: list[dict] | None = None) -> tuple[list[dict], dict]:
    """Hapus cuplikan putar ulang, teks berulang yang panjang, dan loop (kemunculan pertama dipertahankan).
    Segmen asli tidak diubah. Return (segmen bersih, ringkasan jumlah yang dihapus)."""
    buang_seg = {i for i, s in enumerate(segs)
                 if porsi_kena(s["start"], s["end"], [(a["start"], a["end"]) for a in audio_ulang or []]) >= 0.5}
    n_audio = len(buang_seg)
    teks = teks_berulang(segs)
    if len(teks):
        panjang = teks.groupby("rangkaian")["kata"].transform("sum") >= KATA_MIN_HAPUS
        buang_seg |= {int(i) for i in teks.loc[panjang, "i"]}
    n_teks = len(buang_seg) - n_audio
    sisa = [s for i, s in enumerate(segs) if i not in buang_seg]

    buang_kata = set().union(*[x["buang"] for x in loop_halusinasi(sisa)], set())
    hasil = []
    for i, s in enumerate(sisa):
        kata = s["text"].split()
        simpan = [w for p, w in enumerate(kata) if (i, p) not in buang_kata]
        if any(re.search(r"\w", w) for w in simpan):
            hasil.append(s if len(simpan) == len(kata) else {**s, "text": " ".join(simpan)})
    return hasil, {"segmen_awal": len(segs), "dihapus_audio_ulang": n_audio, "dihapus_teks_ulang": n_teks,
                   "kata_loop_dihapus": len(buang_kata), "segmen_akhir": len(hasil)}


# ---------------------------------------------------------------- potongan +-30 detik (sebelum split)
def _ngram(teks: str, n: int = NGRAM_POTONGAN) -> set[tuple[str, ...]]:
    k = teks.split()
    return {tuple(k[i:i + n]) for i in range(len(k) - n + 1)}


def duplikat_potongan(teks: list[str], mirip_min: float = MIRIP_MIN, porsi_min: float = PORSI_NGRAM_MIN) -> pd.DataFrame:
    """Potongan yang duplikat dari potongan SEBELUMNYA, dari rapat mana pun.
    Duplikat = kemiripan karakter >= mirip_min, ATAU >= porsi_min rangkaian 5 katanya sama (menangkap
    cuplikan sama yang batas potongannya bergeser). Return: pos, pos_asli, kemiripan, porsi_ngram."""
    nt = [normal(t) for t in teks]
    mirip = process.cdist(nt, nt, scorer=fuzz.ratio, dtype=np.float32) / 100
    ng, baris, dibuang = [_ngram(t) for t in nt], [], set()
    for i in range(1, len(nt)):
        calon = [j for j in range(i) if j not in dibuang]
        porsi = {j: len(ng[i] & ng[j]) / max(min(len(ng[i]), len(ng[j])), 1) for j in calon}
        j = max(calon, key=lambda j: max(mirip[i, j] / mirip_min, porsi[j] / porsi_min))
        if mirip[i, j] >= mirip_min or porsi[j] >= porsi_min:
            dibuang.add(i)
            baris.append({"pos": i, "pos_asli": j, "kemiripan": round(float(mirip[i, j]), 3), "porsi_ngram": round(porsi[j], 3)})
    return pd.DataFrame(baris, columns=["pos", "pos_asli", "kemiripan", "porsi_ngram"])


def kemiripan_maks(latih: list[str], uji: list[str]) -> np.ndarray:
    """Kemiripan tertinggi tiap potongan uji terhadap data latih (pemeriksaan akhir kebocoran)."""
    return process.cdist([normal(t) for t in uji], [normal(t) for t in latih], scorer=fuzz.ratio,
                         dtype=np.float32).max(axis=1) / 100
