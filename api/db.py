"""Koneksi MongoDB, validasi skema ringan, dan index.

Alamat database dibaca dari MONGODB_URI di file .env (contoh: .env.example). Nama database diambil dari akhir alamat
(`mongodb://localhost:27017/notulen` -> `notulen`).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pymongo import ASCENDING, DESCENDING, TEXT, MongoClient
from pymongo.database import Database

ROOT = Path(__file__).resolve().parents[1]
URI_BAWAAN = "mongodb://localhost:27017/notulen"
DB_BAWAAN = "notulen"


def mongodb_uri() -> str:
    load_dotenv(ROOT / ".env")
    return os.environ.get("MONGODB_URI") or URI_BAWAAN


@lru_cache(maxsize=1)
def klien() -> MongoClient:
    # timeout pendek: kalau layanan MongoDB mati, API langsung tahu (503) daripada menunggu 30 detik
    return MongoClient(mongodb_uri(), serverSelectionTimeoutMS=3000, tz_aware=True)


def get_db() -> Database:
    return klien().get_default_database(DB_BAWAAN)


# Validasi ringan: field wajib dan tipenya. validationLevel "moderate" = dokumen lama yang sudah tidak cocok tetap
# boleh diubah, dokumen baru wajib cocok.
SKEMA = {
    "meetings": {"bsonType": "object",
                 "required": ["_id", "judul", "durasi_detik", "kategori_distribusi", "topik_dominan", "status"],
                 "properties": {"_id": {"bsonType": "string"}, "judul": {"bsonType": "string"},
                                "tanggal": {"bsonType": ["date", "null"]},
                                "durasi_detik": {"bsonType": ["double", "int", "long"], "minimum": 0},
                                "kategori_utama": {"bsonType": ["string", "null"]},
                                "kategori_distribusi": {"bsonType": "object"},
                                "topik_dominan": {"bsonType": "array"},
                                "status": {"enum": ["antre", "diproses", "selesai", "gagal"]}}},
    "segments": {"bsonType": "object",
                 "required": ["_id", "id_rapat", "start", "end", "teks"],
                 "properties": {"_id": {"bsonType": "string"}, "id_rapat": {"bsonType": "string"},
                                "start": {"bsonType": ["double", "int", "long"]},
                                "end": {"bsonType": ["double", "int", "long"]},
                                "teks": {"bsonType": "string"},
                                "kategori_prediksi": {"bsonType": ["string", "null"]},
                                "skor_keyakinan": {"bsonType": ["double", "int", "null"], "minimum": 0, "maximum": 1},
                                "topik": {"bsonType": ["int", "long", "null"]}}},
    "topik": {"bsonType": "object", "required": ["_id", "nama", "kata_kunci", "model"],
              "properties": {"_id": {"bsonType": ["int", "long"]}, "nama": {"bsonType": "string"},
                             "kata_kunci": {"bsonType": "array"}, "model": {"bsonType": "string"}}},
}


def siapkan_koleksi(db: Database) -> None:
    """Buat koleksi (kalau belum ada) lengkap dengan validator skema."""
    ada = set(db.list_collection_names())
    for nama, skema in SKEMA.items():
        opsi = {"validator": {"$jsonSchema": skema}, "validationLevel": "moderate"}
        if nama in ada:
            db.command("collMod", nama, **opsi)
        else:
            db.create_collection(nama, **opsi)


def siapkan_indeks(db: Database) -> None:
    """Text index untuk pencarian + index biasa untuk filter dan join.

    MongoDB tidak punya stemmer bahasa Indonesia, jadi text index memakai default_language="none" (tanpa stemming
    dan tanpa stopword bawaan). Stemming ditangani sendiri: kata pencarian di-stem lalu dicocokkan ke teks_bersih.
    Satu koleksi hanya boleh punya satu text index.
    """
    db.meetings.create_index([("judul", TEXT), ("kata_kunci", TEXT), ("ringkasan.teks", TEXT)], name="cari_teks",
                             default_language="none", weights={"judul": 5, "kata_kunci": 3, "ringkasan.teks": 1})
    db.segments.create_index([("teks", TEXT), ("teks_bersih", TEXT)], name="cari_teks", default_language="none")
    db.segments.create_index([("id_rapat", ASCENDING), ("start", ASCENDING)], name="rapat_waktu")
    db.segments.create_index("topik", name="topik")
    db.meetings.create_index([("tanggal", DESCENDING)], name="tanggal")
    db.meetings.create_index("kategori_utama", name="kategori_utama")
