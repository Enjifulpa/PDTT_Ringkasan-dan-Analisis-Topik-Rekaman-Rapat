"""Buat contoh respons API (api/mock/*.json) dari hasil notebook yang sudah dianonimkan.

Sumber: outputs/mongo_export/{meetings,segments}.json, outputs/tables/H_*.csv, models/pipeline_config.json.
Jalankan dari folder proyek:  python api/mock/buat_mock.py

Contoh ini hanya untuk tim web (bentuk JSON). Angka skor relevansi dihitung sederhana (jumlah kata yang cocok),
bukan skor teks MongoDB. Teks panjang (transkrip, segmen) dipotong supaya file kecil.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXPORT, TAB = ROOT / "outputs/mongo_export", ROOT / "outputs/tables"
AMBANG_KEYAKINAN = 0.5          # skor_keyakinan < ambang -> segmen ditandai perlu_dicek
DIBUAT = "2026-12-22T10:15:00+08:00"

meetings = {m["_id"]: m for m in json.loads((EXPORT / "meetings.json").read_text(encoding="utf-8"))}
segments = json.loads((EXPORT / "segments.json").read_text(encoding="utf-8"))
cfg = json.loads((ROOT / "models/pipeline_config.json").read_text(encoding="utf-8"))
seg_per_rapat: dict[str, list[dict]] = {}
for s in segments:
    seg_per_rapat.setdefault(s["id_rapat"], []).append(s)


def jam(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def tanggal(m: dict) -> str | None:
    d = m.get("tanggal")
    return d["$date"][:10] if isinstance(d, dict) else None


def kategori_list(dist: dict) -> list[dict]:
    total = sum(dist.values()) or 1
    return [{"kategori": k, "jumlah_segmen": v, "persen": round(100 * v / total, 1)}
            for k, v in sorted(dist.items(), key=lambda x: -x[1])]


def potong(teks: str, n_kata: int) -> str:
    kata = teks.split()
    return teks if len(kata) <= n_kata else " ".join(kata[:n_kata]) + " …"


def segmen_api(s: dict) -> dict:
    skor = s["skor_keyakinan"]
    return {"id_segmen": s["_id"], "start": s["start"], "end": s["end"], "waktu": jam(s["start"]),
            "teks": s["teks"], "kategori": s["kategori_prediksi"], "skor_keyakinan": skor,
            "perlu_dicek": skor is not None and skor < AMBANG_KEYAKINAN}


def rapat_detail(i: str, n_segmen: int | None = None, n_kata_transkrip: int | None = None) -> dict:
    m = meetings[i]
    segs = [segmen_api(s) for s in seg_per_rapat[i]]
    kat = kategori_list(m["kategori_distribusi"])
    return {
        "id_rapat": i, "status": "selesai",
        "judul": m["judul"], "tanggal": tanggal(m), "instansi_unit": m["instansi_unit"], "sumber": m["sumber"],
        "durasi_detik": m["durasi_detik"],
        "kategori_utama": kat[0]["kategori"] if kat else None,
        "kategori_distribusi": kat,
        "topik_dominan": m["topik_dominan"],
        "kata_kunci": m["kata_kunci"],
        "ringkasan": [{**k, "waktu": jam(k["start"])} for k in m["ringkasan"]],
        "transkrip": potong(m["transkrip"], n_kata_transkrip) if n_kata_transkrip else m["transkrip"],
        "jumlah_segmen": len(segs),
        "segmen_perlu_dicek": sum(s["perlu_dicek"] for s in segs),
        "segmen": segs[:n_segmen] if n_segmen else segs,
        "model": {"whisper": m["model"]["whisper"], "klasifikasi": cfg["classifier_name"], "topik": cfg["topic_model"],
                  "ringkasan": cfg["summary_method"]},
        "dibuat_pada": DIBUAT,
    }


def rapat_ringkas(i: str) -> dict:
    d = rapat_detail(i)
    return {k: d[k] for k in ["id_rapat", "judul", "tanggal", "instansi_unit", "durasi_detik", "kategori_utama"]} | {
        "topik_dominan": d["topik_dominan"][:1], "kata_kunci": d["kata_kunci"][:5],
        "ringkasan_singkat": [k["teks"] for k in d["ringkasan"][:3]]}


def cari(q: str, halaman: int = 1, per_halaman: int = 10) -> dict:
    kata = [w for w in re.findall(r"\w+", q.lower()) if len(w) > 1]
    pola = re.compile(r"\b(" + "|".join(map(re.escape, kata)) + r")\w*", re.I)
    hasil = []
    for i in meetings:
        cocok = [(len(pola.findall(s["teks"])), s) for s in seg_per_rapat[i]]
        cocok = sorted([c for c in cocok if c[0]], key=lambda c: -c[0])
        if not cocok:
            continue
        skor = round(sum(c for c, _ in cocok) / len(seg_per_rapat[i]), 3)
        cuplikan = [{"id_segmen": s["_id"], "start": s["start"], "waktu": jam(s["start"]),
                     "teks": potong(s["teks"], 45), "kata_cocok": sorted({w.lower() for w in pola.findall(s["teks"])}),
                     "kategori": s["kategori_prediksi"]} for _, s in cocok[:3]]
        hasil.append(rapat_ringkas(i) | {"skor_relevansi": skor, "jumlah_segmen_cocok": len(cocok), "cuplikan": cuplikan})
    hasil.sort(key=lambda r: -r["skor_relevansi"])
    a = (halaman - 1) * per_halaman
    return {"q": q, "filter": {"kategori": None, "dari": None, "sampai": None}, "total": len(hasil),
            "halaman": halaman, "per_halaman": per_halaman, "hasil": hasil[a:a + per_halaman]}


def statistik() -> dict:
    kw = pd.read_csv(TAB / "H_kata_kunci_semua_topic_model.csv", encoding="utf-8-sig")
    kw = kw[kw["model"] == cfg["topic_model"]].reset_index(drop=True)
    frek = pd.read_csv(TAB / "H_frekuensi_topik.csv", encoding="utf-8-sig").set_index("topik")
    dom = {i: m["topik_dominan"][0] for i, m in meetings.items() if m["topik_dominan"]}
    topik = []
    for t, r in kw.iterrows():
        rapat = sorted(i for i, d in dom.items() if d["topik"] == t)
        topik.append({"topik": int(t), "nama": r["nama_topik"], "kata_kunci": r["kata_kunci"].split(", ")[:8],
                      "jumlah_segmen": int(frek["jumlah_segmen"].get(t, 0)), "persen": float(frek["persen"].get(t, 0.0)),
                      "jumlah_rapat_dominan": len(rapat), "rapat_dominan": rapat})
    topik.sort(key=lambda x: -x["jumlah_segmen"])

    dist = Counter()
    rapat_per_kat = Counter()
    for m in meetings.values():
        dist.update(m["kategori_distribusi"])
        if m["kategori_distribusi"]:
            rapat_per_kat[max(m["kategori_distribusi"], key=m["kategori_distribusi"].get)] += 1
    kategori = [k | {"jumlah_rapat_utama": rapat_per_kat.get(k["kategori"], 0)} for k in kategori_list(dict(dist))]

    per_rapat = []
    for i, m in meetings.items():
        kat = kategori_list(m["kategori_distribusi"])
        per_rapat.append({"id_rapat": i, "judul": m["judul"], "tanggal": tanggal(m),
                          "kategori_utama": kat[0]["kategori"] if kat else None,
                          "topik_dominan": m["topik_dominan"][0] if m["topik_dominan"] else None})
    tren = Counter()
    for r in per_rapat:
        if r["tanggal"]:
            tren[(r["tanggal"][:4], r["kategori_utama"])] += 1
    tahun = sorted({t for t, _ in tren})
    tren_tahunan = [{"tahun": t, "jumlah_rapat": sum(v for (tt, _), v in tren.items() if tt == t),
                     "kategori_utama": {k: v for (tt, k), v in tren.items() if tt == t}} for t in tahun]

    skor = [s["skor_keyakinan"] for s in segments if s["skor_keyakinan"] is not None]
    rendah = sum(v < AMBANG_KEYAKINAN for v in skor)
    keyakinan = {"ambang": AMBANG_KEYAKINAN, "segmen_keyakinan_rendah": rendah,
                 "persen": round(100 * rendah / max(len(skor), 1), 1)}

    # rekomendasi: aturan sederhana dan deterministik (lihat docs/kontrak_api.md)
    rek = []
    t0 = topik[0]
    rek.append({"jenis": "topik_teratas", "tingkat": "info",
                "judul": f"Topik paling sering dibahas: {t0['nama']}",
                "pesan": f"{pct(t0['persen'])} segmen membahas topik ini; dominan di rapat {', '.join(t0['rapat_dominan']) or '-'}.",
                "tautan": f"/rapat?q={t0['kata_kunci'][0]}"})
    lintas = [t for t in topik if t["jumlah_rapat_dominan"] >= 2]
    if lintas:
        rek.append({"jenis": "isu_lintas_rapat", "tingkat": "info",
                    "judul": f"{len(lintas)} topik dibahas di lebih dari satu rapat",
                    "pesan": "; ".join(f"{t['nama']} ({', '.join(t['rapat_dominan'])})" for t in lintas[:4]) + ".",
                    "tautan": None})
    k0 = next((k for k in kategori if k["kategori"] != "lainnya"), kategori[0])   # "lainnya" = kategori sisa
    rek.append({"jenis": "kategori_terbanyak", "tingkat": "info",
                "judul": f"Kategori terbanyak: {k0['kategori']}",
                "pesan": f"{pct(k0['persen'])} segmen diprediksi {k0['kategori']} ({k0['jumlah_rapat_utama']} rapat).",
                "tautan": f"/rapat?kategori={k0['kategori']}"})
    if keyakinan["persen"] >= 20:
        rek.append({"jenis": "keyakinan_rendah", "tingkat": "perhatian",
                    "judul": f"{pct(keyakinan['persen'])} segmen berkeyakinan rendah",
                    "pesan": f"{rendah} segmen punya skor keyakinan < {str(AMBANG_KEYAKINAN).replace('.', ',')}. Periksa kategorinya sebelum "
                             "dipakai untuk laporan; kalau banyak yang salah, tambah label dan latih ulang model.",
                    "tautan": None})
    tanpa_tgl = [r["id_rapat"] for r in per_rapat if not r["tanggal"]]
    if tanpa_tgl:
        rek.append({"jenis": "metadata_kurang", "tingkat": "perhatian",
                    "judul": f"{len(tanpa_tgl)} rapat tanpa tanggal",
                    "pesan": f"Rapat {', '.join(tanpa_tgl)} tidak masuk grafik tren.", "tautan": None})

    return {"filter": {"dari": None, "sampai": None, "kategori": None},
            "ringkasan": {"jumlah_rapat": len(meetings),
                          "total_durasi_menit": round(sum(m["durasi_detik"] for m in meetings.values()) / 60, 1),
                          "jumlah_segmen": len(segments)},
            "model_topik": cfg["topic_model"], "topik": topik, "kategori": kategori, "topik_per_rapat": per_rapat,
            "tren_tahunan": tren_tahunan, "keyakinan": keyakinan, "rekomendasi": rek,
            "dibuat_pada": DIBUAT}


def pct(x: float) -> str:
    return f"{x:.1f}%".replace(".", ",")


def galat(status: int, kode: str, pesan: str, detail: dict | None = None) -> dict:
    return {"error": {"status": status, "kode": kode, "pesan": pesan, "detail": detail or {}}}


def tulis(nama: str, data: dict) -> None:
    (OUT / nama).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{nama}: {(OUT / nama).stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    contoh = "R07"          # kategori campuran dan ada segmen perlu_dicek
    tulis("post_rapat_202_diterima.json", {
        "id_rapat": "U20261222-0001", "status": "antre", "posisi_antrean": 1,
        "perkiraan_selesai_detik": 290, "berkas": {"nama": "rapat_dinkes.mp3", "ukuran_byte": 19_405_312,
                                                     "durasi_detik": 1200.0},
        "tautan_status": "/rapat/U20261222-0001", "dibuat_pada": DIBUAT})
    berkas = {"nama": "rapat_dinkes.mp3", "ukuran_byte": 19_405_312, "durasi_detik": 1200.0}
    tulis("get_rapat_id_diproses.json", {
        "id_rapat": "U20261222-0001", "status": "diproses", "tahap": "transkripsi", "tahap_ke": 2, "jumlah_tahap": 7,
        "progres_persen": 35, "perkiraan_selesai_detik": 205, "berkas": berkas,
        "tautan_status": "/rapat/U20261222-0001", "dibuat_pada": DIBUAT})
    tulis("get_rapat_id_selesai.json", rapat_detail(contoh, n_segmen=8, n_kata_transkrip=80))
    tulis("get_rapat_id_gagal.json", {
        "id_rapat": "U20261222-0002", "status": "gagal", "tahap": "transkripsi", "tahap_ke": 2, "jumlah_tahap": 7,
        "error": galat(422, "AUDIO_TIDAK_TERBACA", "Berkas audio tidak bisa didekode.")["error"],
        "berkas": {"nama": "rekaman_rusak.m4a", "ukuran_byte": 2_097_152, "durasi_detik": 640.0},
        "tautan_status": "/rapat/U20261222-0002", "dibuat_pada": DIBUAT})
    tulis("get_rapat_q_tanah.json", cari("tanah"))
    semua = cari("")  # tanpa q: semua rapat, terbaru dulu
    semua = {"q": None, "filter": semua["filter"], "total": len(meetings), "halaman": 1, "per_halaman": 10,
             "hasil": [rapat_ringkas(i) for i in sorted(meetings, key=lambda i: tanggal(meetings[i]) or "",
                                                         reverse=True)][:10]}
    tulis("get_rapat_semua.json", semua)
    tulis("get_statistik_topik.json", statistik())
    tulis("error_413_berkas_terlalu_besar.json", galat(413, "BERKAS_TERLALU_BESAR",
          "Ukuran berkas melebihi batas 100 MB.", {"ukuran_byte": 157_286_400, "batas_byte": 104_857_600}))
    tulis("error_415_tipe_tidak_didukung.json", galat(415, "TIPE_TIDAK_DIDUKUNG",
          "Tipe berkas tidak didukung. Gunakan WAV, MP3, M4A, OGG, atau FLAC.",
          {"tipe": "video/mp4", "diizinkan": ["audio/wav", "audio/mpeg", "audio/mp4", "audio/ogg", "audio/flac"]}))
    tulis("error_422_validasi.json", galat(422, "VALIDASI_GAGAL", "Isian tidak valid.",
          {"field": "tanggal", "nilai": "22-12-2026", "format": "YYYY-MM-DD"}))
    tulis("error_422_durasi_terlalu_panjang.json", galat(422, "DURASI_TERLALU_PANJANG",
          "Durasi audio 45,0 menit melebihi batas 30 menit. Potong rekamannya menjadi beberapa bagian lalu unggah "
          "satu per satu.", {"durasi_detik": 2700.0, "batas_detik": 1800}))
    tulis("error_404_tidak_ditemukan.json", galat(404, "RAPAT_TIDAK_DITEMUKAN", "Rapat dengan id tersebut tidak ada.",
          {"id_rapat": "U20261222-9999"}))
