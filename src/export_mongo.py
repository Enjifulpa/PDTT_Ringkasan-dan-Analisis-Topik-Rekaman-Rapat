"""Bagian K: bentuk dokumen MongoDB (koleksi `meetings`, `segments`, `topik`) + tulis JSON (Extended JSON).

Impor ke MongoDB (tahap M3), dari folder proyek:  python -m api.impor_mongo
(membaca MONGODB_URI dari .env, mengganti isi ketiga koleksi, lalu membuat index).
"""
from __future__ import annotations

import json
import re
from pathlib import Path


def mongo_date(tanggal: str | None):
    """'2025-03-17' -> {"$date": "2025-03-17T00:00:00Z"} (Extended JSON, terbaca sebagai tipe Date)."""
    if tanggal and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(tanggal).strip()):
        return {"$date": f"{str(tanggal).strip()}T00:00:00Z"}
    return None


def meeting_doc(meta: dict, durasi_detik: float, transkrip: str, ringkasan: list[dict], kata_kunci: list[str],
                topik_dominan: list[dict], kategori_distribusi: dict, model_info: dict) -> dict:
    return {
        "_id": meta["id_rapat"],
        "judul": meta.get("judul") or "",
        "tanggal": mongo_date(meta.get("tanggal")),
        "instansi_unit": meta.get("instansi_unit") or "",
        "sumber": {"url": meta.get("sumber_url") or "", "channel": meta.get("channel") or "",
                   "lisensi": meta.get("lisensi") or ""},
        "durasi_detik": round(float(durasi_detik), 1),
        "transkrip": transkrip,                          # sudah dianonimkan
        "ringkasan": [{"start": round(k["start"], 1), "end": round(k["end"], 1), "teks": k["text"]} for k in ringkasan],
        "kata_kunci": kata_kunci,
        "topik_dominan": topik_dominan,                  # [{"topik": .., "nama": .., "bobot": ..}]
        "kategori_distribusi": kategori_distribusi,      # {"anggaran": 12, ...}
        "kategori_utama": kategori_utama(kategori_distribusi),
        "model": model_info,
    }


def kategori_utama(kategori_distribusi: dict) -> str | None:
    """Kategori dengan segmen terbanyak (seri: yang muncul lebih dulu di distribusi)."""
    return max(kategori_distribusi, key=kategori_distribusi.get) if kategori_distribusi else None


def segment_doc(id_segmen: str, id_rapat: str, start: float, end: float, teks: str, teks_bersih: str,
                kategori: str | None, skor: float | None, topik: int | None = None) -> dict:
    """`topik` = topik dominan segmen menurut model topik aplikasi (None kalau tidak ada / outlier BERTopic)."""
    return {"_id": id_segmen, "id_rapat": id_rapat, "start": round(float(start), 2), "end": round(float(end), 2),
            "teks": teks, "teks_bersih": teks_bersih, "kategori_prediksi": kategori,
            "skor_keyakinan": None if skor is None else round(float(skor), 4),
            "topik": None if topik is None or int(topik) < 0 else int(topik)}


def topic_docs(kata_topik: dict, nama_topik: dict, model: str, n_kata: int = 10) -> list[dict]:
    """Koleksi `topik`: satu dokumen per topik model aplikasi -> nama dan kata kunci untuk dashboard."""
    return [{"_id": int(t), "nama": nama_topik[t], "kata_kunci": list(kata_topik[t])[:n_kata], "model": model}
            for t in sorted(kata_topik)]


def write_json(docs: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
