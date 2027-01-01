"""Kembalikan database ke 14 rapat bawaan: hapus semua rapat hasil unggahan (demo) beserta segmennya.

Rapat bawaan = id yang ada di outputs/mongo_export/meetings.json (hasil notebook); rapat itu tidak pernah disentuh.
Jalankan dari folder proyek:  python scripts/demo_reset.py          (atau klik demo_reset.bat)
Pilihan:  --coba  tampilkan yang akan dihapus tanpa menghapus.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from api.db import get_db  # noqa: E402

EKSPOR = ROOT / "outputs" / "mongo_export" / "meetings.json"


def id_bawaan() -> set[str]:
    teks = EKSPOR.read_text(encoding="utf-8")
    docs = json.loads(teks) if teks.lstrip().startswith("[") else [json.loads(b) for b in teks.splitlines() if b.strip()]
    return {d["_id"] for d in docs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--coba", action="store_true", help="hanya tampilkan, jangan hapus")
    args = ap.parse_args()

    bawaan = id_bawaan()
    db = get_db()
    demo = list(db.meetings.find({"_id": {"$nin": sorted(bawaan)}}, {"judul": 1, "status": 1}).sort("_id", 1))
    if not demo:
        print("Tidak ada rapat demo. Database sudah berisi rapat bawaan saja.")
    for m in demo:
        n_seg = db.segments.count_documents({"id_rapat": m["_id"]})
        print(f"{'akan dihapus' if args.coba else 'hapus'}: {m['_id']}  [{m.get('status')}]  "
              f"{m.get('judul') or '(tanpa judul)'}  ({n_seg} segmen)")
        if not args.coba:
            db.segments.delete_many({"id_rapat": m["_id"]})
            db.meetings.delete_one({"_id": m["_id"]})

    ada = db.meetings.count_documents({})
    hilang = sorted(bawaan - {d["_id"] for d in db.meetings.find({}, {"_id": 1})})
    print(f"Jumlah rapat sekarang: {ada} (bawaan: {len(bawaan)})")
    if hilang:
        print("PERINGATAN: rapat bawaan hilang:", ", ".join(hilang))
        print("Pulihkan dengan:  .venv\\Scripts\\python.exe -m api.impor_mongo")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
