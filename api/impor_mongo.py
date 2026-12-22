"""Impor hasil notebook (outputs/mongo_export/*.json) ke MongoDB, lalu buat validator dan index.

Jalankan dari folder proyek (layanan MongoDB harus menyala, lihat README):
  python -m api.impor_mongo

Dokumen diganti per _id (upsert), jadi aman dijalankan ulang. Rapat hasil unggahan aplikasi (POST /rapat) yang tidak
ada di file ekspor tidak ikut terhapus. Segmen milik rapat yang diimpor diganti seluruhnya. Koleksi `topik` (model topik
aplikasi) diganti seluruhnya. Pakai --kosongkan untuk menghapus ketiga koleksi dulu.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from bson import json_util
from pymongo import ReplaceOne
from pymongo.errors import ServerSelectionTimeoutError

from api.db import ROOT, get_db, mongodb_uri, siapkan_indeks, siapkan_koleksi


def baca(path: Path) -> list[dict]:
    return json_util.loads(path.read_text(encoding="utf-8"))     # {"$date": ...} -> datetime


def impor(folder: Path, kosongkan: bool = False, db=None) -> dict:
    """db: database tujuan (bawaan: dari MONGODB_URI). Pengujian memakai database terpisah."""
    meetings, segments = baca(folder / "meetings.json"), baca(folder / "segments.json")
    topik = baca(folder / "topik.json") if (folder / "topik.json").exists() else []
    sekarang = datetime.now(timezone.utc)
    for m in meetings:
        m.setdefault("status", "selesai")
        m.setdefault("dibuat_pada", sekarang)
        if "kategori_utama" not in m:           # ekspor lama (sebelum field ini ada)
            d = m.get("kategori_distribusi") or {}
            m["kategori_utama"] = max(d, key=d.get) if d else None

    db = get_db() if db is None else db
    db.client.admin.command("ping")
    if kosongkan:
        for nama in ("meetings", "segments", "topik"):
            db.drop_collection(nama)
    siapkan_koleksi(db)

    id_rapat = [m["_id"] for m in meetings]
    db.meetings.bulk_write([ReplaceOne({"_id": m["_id"]}, m, upsert=True) for m in meetings])
    db.segments.delete_many({"id_rapat": {"$in": id_rapat}})
    if segments:
        db.segments.insert_many(segments)
    if topik:
        db.topik.delete_many({})
        db.topik.insert_many(topik)
    siapkan_indeks(db)
    return {"database": db.name, "meetings": db.meetings.count_documents({}),
            "segments": db.segments.count_documents({}), "topik": db.topik.count_documents({}),
            "diimpor": {"meetings": len(meetings), "segments": len(segments), "topik": len(topik)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folder", type=Path, default=ROOT / "outputs" / "mongo_export")
    ap.add_argument("--kosongkan", action="store_true", help="hapus koleksi meetings, segments, topik dulu")
    a = ap.parse_args()
    try:
        hasil = impor(a.folder, a.kosongkan)
    except ServerSelectionTimeoutError:
        raise SystemExit(f"MongoDB tidak bisa dihubungi di {mongodb_uri()}. Nyalakan dulu: scripts\\mongo-nyala")
    print(f"Database {hasil['database']}: diimpor {hasil['diimpor']}")
    print(f"Isi koleksi sekarang: meetings {hasil['meetings']}, segments {hasil['segments']}, topik {hasil['topik']}")
    db = get_db()
    for nama in ("meetings", "segments", "topik"):
        print(f"  index {nama}: {', '.join(db[nama].index_information())}")


if __name__ == "__main__":
    main()
