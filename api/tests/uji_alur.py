"""Uji alur lengkap dengan server sungguhan (Whisper small): unggah -> status -> selesai -> pencarian -> dashboard.

1. Nyalakan MongoDB (scripts\\mongo-nyala) dan server:  python -m uvicorn api.main:app --port 8000
2. Di terminal lain:  python -m api.tests.uji_alur data/demo/<klip>.wav
   Rapat uji dihapus lagi dari database setelah selesai; tambahkan --simpan untuk menyimpannya.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx

from api.db import get_db


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("berkas", type=Path)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--simpan", action="store_true", help="jangan hapus rapat uji dari database")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.url, timeout=60)
    awal = c.get("/statistik/topik").json()["ringkasan"]

    t0 = time.time()
    with a.berkas.open("rb") as f:
        r = c.post("/rapat", files={"berkas": (a.berkas.name, f, "audio/wav")},
                   data={"judul": "Demo unggah: rapat pendidikan (klip 2,5 menit)", "tanggal": "2026-12-22",
                         "instansi_unit": "Uji aplikasi"})
    print(f"POST /rapat -> {r.status_code} {r.json()}")
    assert r.status_code == 202, r.text
    id_rapat = r.json()["id_rapat"]

    terakhir = None
    while True:
        d = c.get(f"/rapat/{id_rapat}").json()
        info = (d["status"], d.get("tahap"), d.get("progres_persen"))
        if info != terakhir:
            print(f"  {time.time() - t0:6.1f}s  status={d['status']:<9} tahap={d.get('tahap') or '-':<16} "
                  f"tahap_ke={d.get('tahap_ke', '-')}/{d.get('jumlah_tahap', '-')} progres={d.get('progres_persen', '-')}%"
                  f"  perkiraan_sisa={d.get('perkiraan_selesai_detik', '-')} s")
            terakhir = info
        if d["status"] in ("selesai", "gagal"):
            break
        time.sleep(1)
    assert d["status"] == "selesai", d
    print(f"\nSelesai dalam {time.time() - t0:.0f} detik. kategori_utama={d['kategori_utama']}, "
          f"segmen={d['jumlah_segmen']} (perlu dicek {d['segmen_perlu_dicek']}), model={d['model']}")
    print("  topik_dominan:", [(t["topik"], t["nama"], t["bobot"]) for t in d["topik_dominan"]])
    print("  kata_kunci:", d["kata_kunci"])
    print("  ringkasan[0]:", d["ringkasan"][0] if d["ringkasan"] else None)

    kata = d["kata_kunci"][0].split()[0]
    cari = c.get("/rapat", params={"q": kata}).json()
    posisi = [h["id_rapat"] for h in cari["hasil"]]
    print(f"\nGET /rapat?q={kata} -> total {cari['total']}, {id_rapat} di posisi "
          f"{posisi.index(id_rapat) + 1 if id_rapat in posisi else 'TIDAK ADA'} dari {posisi}")
    judul = c.get("/rapat", params={"q": "demo unggah"}).json()
    print(f"GET /rapat?q=demo unggah -> {[h['id_rapat'] for h in judul['hasil']]}")
    st = c.get("/statistik/topik").json()
    per = {x["id_rapat"]: x for x in st["topik_per_rapat"]}
    print(f"GET /statistik/topik -> jumlah_rapat {awal['jumlah_rapat']} -> {st['ringkasan']['jumlah_rapat']}, "
          f"segmen {awal['jumlah_segmen']} -> {st['ringkasan']['jumlah_segmen']}; baris rapat: {per.get(id_rapat)}")
    ok = (id_rapat in posisi and id_rapat in [h["id_rapat"] for h in judul["hasil"]] and id_rapat in per
          and st["ringkasan"]["jumlah_rapat"] == awal["jumlah_rapat"] + 1)

    if not a.simpan:
        db = get_db()
        db.segments.delete_many({"id_rapat": id_rapat})
        db.meetings.delete_one({"_id": id_rapat})
        print(f"\nRapat uji {id_rapat} dihapus dari database (pakai --simpan untuk menyimpannya).")
    print("ALUR OK" if ok else "ALUR GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
