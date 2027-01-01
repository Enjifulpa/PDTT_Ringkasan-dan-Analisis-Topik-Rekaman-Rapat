"""Uji semua endpoint API (MongoDB harus menyala). Memakai database terpisah `notulen_uji`, jadi data asli aman.

Jalankan dari folder proyek:  python -m pytest api/tests -q

POST /rapat di sini memakai pipeline palsu (cepat) supaya alur antre -> diproses -> selesai bisa diuji dalam
hitungan detik. Uji dengan Whisper sungguhan: api/tests/uji_alur.py (server harus jalan).
"""
from __future__ import annotations

import io
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from pymongo import MongoClient

from api import validasi
from api.db import ROOT, klien
from api.impor_mongo import impor
from api.main import FOLDER_LOG, buat_app
from src.export_mongo import meeting_doc, segment_doc

DB_UJI = "notulen_uji"
KATA_UNIK = "zebrakopi"            # hanya ada di rapat hasil pipeline palsu
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")     # peringatan dari paket Sastrawi


def db_uji():
    return klien().get_database(DB_UJI)


class PipelinePalsu:
    """Meniru NotulenPipeline.run: memanggil progres tiap tahap lalu mengembalikan dokumen siap simpan."""

    def run(self, audio_path, id_rapat, meta, work_dir=None, progres=None):
        for tahap in ("praproses_audio", "transkripsi", "preprocessing", "klasifikasi", "topik", "ringkasan"):
            progres(tahap, 50)
            time.sleep(0.05)
        if (meta.get("judul") or "").startswith("PAKSA GAGAL"):
            raise RuntimeError("gagal buatan untuk pengujian")
        teks = f"Pembahasan anggaran sekolah dan guru honorer {KATA_UNIK} di kabupaten"
        segs = [segment_doc(f"{id_rapat}_0000", id_rapat, 0, 30, teks, "bahas anggar sekolah guru honorer",
                            "pendidikan", 0.81, 8),
                segment_doc(f"{id_rapat}_0001", id_rapat, 30, 60, "Lanjut soal jalan desa", "lanjut jalan desa",
                            "infrastruktur", 0.42, 2)]
        m = meeting_doc(meta, 60.0, teks, [{"start": 1.0, "end": 5.0, "text": teks}], [KATA_UNIK, "guru honorer"],
                        [{"topik": 8, "nama": "didik / masa / guru", "bobot": 0.6}],
                        {"pendidikan": 1, "infrastruktur": 1},
                        {"whisper": "palsu", "klasifikasi": "palsu", "topik": "NMF k=11", "ringkasan": "palsu"})
        return {"meeting": m, "segments": segs, "notulen_md": ""}


@pytest.fixture(scope="module")
def client():
    db = db_uji()
    impor(ROOT / "outputs" / "mongo_export", kosongkan=True, db=db)
    app = buat_app(get_db_fn=db_uji, buat_pipeline=PipelinePalsu)
    with TestClient(app) as c:
        yield c
    klien().drop_database(DB_UJI)


@pytest.fixture(scope="module")
def audio(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("audio")
    sr = 16000
    y = (0.1 * np.sin(2 * np.pi * 220 * np.arange(3 * sr) / sr)).astype("float32")
    berkas = {"wav": d / "uji.wav"}
    sf.write(berkas["wav"], y, sr, subtype="PCM_16")
    ff = ["ffmpeg", "-v", "error", "-y"]
    berkas["mp3"] = d / "uji.mp3"
    subprocess.run(ff + ["-i", str(berkas["wav"]), str(berkas["mp3"])], check=True)
    berkas["panjang"] = d / "panjang.mp3"           # 31 menit hening, bitrate rendah (±2 MB)
    subprocess.run(ff + ["-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", "1860", "-b:a", "8k",
                         str(berkas["panjang"])], check=True)
    berkas["video"] = d / "video.m4a"               # video MP4 yang diberi ekstensi audio
    subprocess.run(ff + ["-f", "lavfi", "-i", "testsrc=size=64x64:rate=5", "-f", "lavfi", "-i",
                         "sine=frequency=440", "-t", "2", "-c:v", "libx264", "-c:a", "aac", "-f", "mp4",
                         str(berkas["video"])], check=True)
    berkas["rusak"] = d / "rusak.wav"
    berkas["rusak"].write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64)
    return berkas


def unggah(client, path: Path, nama: str | None = None, tipe: str = "audio/wav", **form):
    with open(path, "rb") as f:
        return client.post("/rapat", files={"berkas": (nama or path.name, f, tipe)}, data=form)


def galat(r, status: int, kode: str):
    assert r.status_code == status, r.text
    e = r.json()["error"]
    assert e["status"] == status and e["kode"] == kode and isinstance(e["pesan"], str) and "detail" in e
    return e


def tunggu(client, id_rapat: str, batas_detik: float = 20) -> tuple[dict, set]:
    dilihat, t0 = set(), time.time()
    while time.time() - t0 < batas_detik:
        r = client.get(f"/rapat/{id_rapat}")
        assert r.status_code == 200
        d = r.json()
        dilihat.add((d["status"], d.get("tahap")))
        if d["status"] in ("selesai", "gagal"):
            return d, dilihat
        time.sleep(0.02)
    raise AssertionError(f"{id_rapat} tidak selesai dalam {batas_detik} detik")


# ---------------------------------------------------------------- GET
def test_statistik(client):
    r = client.get("/statistik/topik")
    assert r.status_code == 200
    d = r.json()
    assert d["ringkasan"] == {"jumlah_rapat": 14, "total_durasi_menit": 280.0, "jumlah_segmen": 411}
    assert d["model_topik"] == "NMF k=11" and len(d["topik"]) == 11
    assert {x["jenis"] for x in d["rekomendasi"]} >= {"topik_teratas", "kategori_terbanyak"}


def test_statistik_filter(client):
    d = client.get("/statistik/topik", params={"kategori": "tata_ruang"}).json()
    assert all(r["kategori_utama"] == "tata_ruang" for r in d["topik_per_rapat"])
    d = client.get("/statistik/topik", params={"dari": "2026-07-01", "sampai": "2026-07-09"}).json()
    assert [r["id_rapat"] for r in d["topik_per_rapat"]] == ["R08"]


def test_cari(client):
    d = client.get("/rapat", params={"q": "tanah"}).json()
    assert d["total"] == 7 and d["hasil"][0]["id_rapat"] == "R02"
    h = d["hasil"][0]
    assert h["skor_relevansi"] > 0 and h["jumlah_segmen_cocok"] > 0 and 1 <= len(h["cuplikan"]) <= 3
    assert "tanah" in h["cuplikan"][0]["kata_cocok"]


def test_cari_stem_dan_kosong(client):
    assert client.get("/rapat", params={"q": "pertanahan"}).json()["total"] > 0
    assert client.get("/rapat", params={"q": "zzzqqq"}).json()["total"] == 0


def test_daftar_halaman(client):
    d = client.get("/rapat").json()
    assert d["total"] == 14 and len(d["hasil"]) == 10 and d["q"] is None
    tgl = [h["tanggal"] for h in d["hasil"]]
    assert tgl == sorted(tgl, reverse=True)
    assert len(client.get("/rapat", params={"halaman": 2}).json()["hasil"]) == 4


def test_detail(client):
    d = client.get("/rapat/R07").json()
    assert d["status"] == "selesai" and d["jumlah_segmen"] == len(d["segmen"]) > 0
    assert d["kategori_utama"] == d["kategori_distribusi"][0]["kategori"]
    assert d["segmen_perlu_dicek"] == sum(s["perlu_dicek"] for s in d["segmen"])


def test_404(client):
    e = galat(client.get("/rapat/U20990101-9999"), 404, "RAPAT_TIDAK_DITEMUKAN")
    assert e["detail"]["id_rapat"] == "U20990101-9999"
    galat(client.get("/tidak-ada"), 404, "TIDAK_DITEMUKAN")


@pytest.mark.parametrize("params,field", [({"per_halaman": 51}, "per_halaman"), ({"halaman": 0}, "halaman"),
                                          ({"dari": "22-12-2026"}, "dari"), ({"kategori": "olahraga"}, "kategori")])
def test_422_parameter(client, params, field):
    assert galat(client.get("/rapat", params=params), 422, "VALIDASI_GAGAL")["detail"]["field"] == field


def test_503_database_mati():
    mati = MongoClient("mongodb://localhost:27999/x", serverSelectionTimeoutMS=300)
    app = buat_app(get_db_fn=lambda: mati.get_database("x"), buat_pipeline=PipelinePalsu)
    with TestClient(app) as c:
        galat(c.get("/statistik/topik"), 503, "DATABASE_TIDAK_TERSEDIA")
        galat(c.get("/rapat", params={"q": "tanah"}), 503, "DATABASE_TIDAK_TERSEDIA")


# ---------------------------------------------------------------- POST: validasi
def test_400_tanpa_berkas(client):
    galat(client.post("/rapat", data={"judul": "x"}), 400, "BERKAS_KOSONG")


def test_400_berkas_kosong(client, tmp_path):
    p = tmp_path / "kosong.wav"
    p.write_bytes(b"")
    galat(unggah(client, p), 400, "BERKAS_KOSONG")


def test_415_ekstensi(client, tmp_path):
    p = tmp_path / "catatan.txt"
    p.write_text("bukan audio")
    galat(unggah(client, p, tipe="text/plain"), 415, "TIPE_TIDAK_DIDUKUNG")


def test_415_isi_bukan_audio(client, tmp_path):
    p = tmp_path / "palsu.wav"
    p.write_text("teks biasa yang diberi nama .wav" * 10)
    galat(unggah(client, p), 415, "TIPE_TIDAK_DIDUKUNG")


def test_415_mime_video(client, audio):
    e = galat(unggah(client, audio["wav"], tipe="video/mp4"), 415, "TIPE_TIDAK_DIDUKUNG")
    assert e["detail"]["tipe"] == "video/mp4"


def test_415_isi_video(client, audio):
    galat(unggah(client, audio["video"], tipe="audio/mp4"), 415, "TIPE_TIDAK_DIDUKUNG")


def test_422_audio_rusak(client, audio):
    galat(unggah(client, audio["rusak"]), 422, "AUDIO_TIDAK_TERBACA")


def test_422_durasi(client, audio):
    e = galat(unggah(client, audio["panjang"], tipe="audio/mpeg"), 422, "DURASI_TERLALU_PANJANG")
    assert e["detail"]["batas_detik"] == 1800 and e["detail"]["durasi_detik"] > 1800
    assert "30 menit" in e["pesan"]


def test_422_isian(client, audio):
    e = galat(unggah(client, audio["wav"], tanggal="22-12-2026"), 422, "VALIDASI_GAGAL")
    assert e["detail"] == {"field": "tanggal", "nilai": "22-12-2026", "format": "YYYY-MM-DD"}
    galat(unggah(client, audio["wav"], judul="x" * 201), 422, "VALIDASI_GAGAL")
    galat(unggah(client, audio["wav"], sumber_url="bukan-url"), 422, "VALIDASI_GAGAL")


def test_413_middleware(client, audio, monkeypatch):
    monkeypatch.setattr(validasi, "BATAS_BYTE", 50_000)
    monkeypatch.setattr(validasi.BatasUnggahMiddleware, "CADANGAN", 0)
    besar = io.BytesIO(open(audio["wav"], "rb").read() * 2)      # ±190 KB
    e = galat(client.post("/rapat", files={"berkas": ("besar.wav", besar, "audio/wav")}), 413, "BERKAS_TERLALU_BESAR")
    assert e["detail"]["batas_byte"] == 50_000


def test_413_saat_simpan(client, audio, monkeypatch):
    monkeypatch.setattr(validasi, "BATAS_BYTE", 50_000)          # middleware masih memberi cadangan 1 MB
    galat(unggah(client, audio["wav"]), 413, "BERKAS_TERLALU_BESAR")
    assert not list((ROOT / "data" / "uploads").glob("tmp_*"))   # berkas sementara dihapus


# ---------------------------------------------------------------- POST: alur latar belakang
def test_alur_unggah_sampai_dashboard(client, audio):
    sebelum = client.get("/statistik/topik").json()["ringkasan"]["jumlah_rapat"]
    r = unggah(client, audio["mp3"], tipe="audio/mpeg", judul="Rapat uji pendidikan", tanggal="2026-12-20",
               instansi_unit="Dinas Uji")
    assert r.status_code == 202, r.text
    d = r.json()
    assert d["status"] == "antre" and d["id_rapat"].startswith("U") and r.headers["location"] == d["tautan_status"]
    assert d["posisi_antrean"] >= 1 and d["perkiraan_selesai_detik"] > 0 and d["berkas"]["durasi_detik"] == 3.0
    hasil, dilihat = tunggu(client, d["id_rapat"])
    assert hasil["status"] == "selesai", hasil
    assert hasil["judul"] == "Rapat uji pendidikan" and hasil["tanggal"] == "2026-12-20"
    assert hasil["kategori_utama"] in ("pendidikan", "infrastruktur") and hasil["segmen_perlu_dicek"] == 1
    assert {t for s, t in dilihat if s == "diproses"} <= {"praproses_audio", "transkripsi", "preprocessing",
                                                         "klasifikasi", "topik", "ringkasan", "simpan"}
    cari = client.get("/rapat", params={"q": KATA_UNIK}).json()
    assert [h["id_rapat"] for h in cari["hasil"]] == [d["id_rapat"]]
    st = client.get("/statistik/topik").json()
    assert st["ringkasan"]["jumlah_rapat"] == sebelum + 1
    assert d["id_rapat"] in [x["id_rapat"] for x in st["topik_per_rapat"]]
    assert not (ROOT / "data" / "uploads" / f"{d['id_rapat']}.mp3").exists()   # audio dihapus setelah diproses


def test_status_diproses_punya_tahap(client, audio):
    r = unggah(client, audio["wav"], judul="Rapat uji tahap")
    id_rapat = r.json()["id_rapat"]
    hasil, dilihat = tunggu(client, id_rapat)
    tahap = [t for s, t in dilihat if s == "diproses" and t]
    assert hasil["status"] == "selesai" and tahap, dilihat
    d = db_uji().meetings.find_one({"_id": id_rapat})
    assert d["progres_persen"] == 100 and d["waktu_proses_detik"] >= 0


def test_alur_gagal(client, audio):
    r = unggah(client, audio["wav"], judul="PAKSA GAGAL kudanilgagal")
    hasil, _ = tunggu(client, r.json()["id_rapat"])
    assert hasil["status"] == "gagal" and hasil["error"]["kode"] == "KESALAHAN_SERVER"
    assert hasil["tahap"] == "ringkasan" and hasil["tahap_ke"] == 6 and hasil["jumlah_tahap"] == 7
    assert client.get("/rapat", params={"q": "kudanilgagal"}).json()["total"] == 0   # rapat gagal tidak dicari


def test_proses_terputus_ditandai_gagal(client):
    db = db_uji()
    db.meetings.insert_one({"_id": "U20990101-0001", "status": "diproses", "tahap": "transkripsi", "judul": "",
                            "durasi_detik": 10.0, "kategori_distribusi": {}, "topik_dominan": []})
    assert client.app.state.pekerja.tandai_terputus() == 1
    d = client.get("/rapat/U20990101-0001").json()
    assert d["status"] == "gagal" and d["error"]["kode"] == "PROSES_TERPUTUS"


def test_log_satu_baris_per_permintaan(client):
    client.get("/rapat/R02")
    baris = (FOLDER_LOG / "api.log").read_text(encoding="utf-8").strip().splitlines()
    assert "GET /rapat/R02 200" in baris[-1]


# ---------------------------------------------------------------- CORS & folder web
def preflight(c, origin: str, path: str = "/rapat", metode: str = "POST"):
    return c.options(path, headers={"Origin": origin, "Access-Control-Request-Method": metode})


@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:8080",
                                    "http://localhost", "https://localhost:8443"])
def test_cors_izinkan_localhost_port_mana_pun(client, origin):
    r = preflight(client, origin)
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == origin
    r = client.get("/rapat/R02", headers={"Origin": origin})
    assert r.headers["access-control-allow-origin"] == origin
    assert "location" in r.headers["access-control-expose-headers"].lower()   # web bisa membaca Location dari 202


@pytest.mark.parametrize("origin", ["https://contoh.com", "http://localhost.contoh.com", "http://192.168.1.5:5173",
                                    "http://evil-localhost:5173"])
def test_cors_tolak_origin_lain(client, origin):
    assert preflight(client, origin).status_code == 400
    assert "access-control-allow-origin" not in client.get("/rapat/R02", headers={"Origin": origin}).headers


def test_cors_diatur_dari_env(client, monkeypatch):
    monkeypatch.setenv("CORS_ORIGIN_REGEX", r"https?://web\.lokal(:\d+)?")
    c = TestClient(buat_app(get_db_fn=db_uji, buat_pipeline=PipelinePalsu))
    assert preflight(c, "http://web.lokal:5173").headers["access-control-allow-origin"] == "http://web.lokal:5173"
    assert preflight(c, "http://localhost:5173").status_code == 400


def test_cors_mati_kalau_kosong(client, monkeypatch):
    monkeypatch.setenv("CORS_ORIGIN_REGEX", "")
    c = TestClient(buat_app(get_db_fn=db_uji, buat_pipeline=PipelinePalsu))
    assert "access-control-allow-origin" not in c.get("/rapat/R02", headers={"Origin": "http://localhost:5173"}).headers


def test_web_statis_di_app(client, tmp_path):
    (tmp_path / "index.html").write_text("<h1>Notulen</h1>", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log(1)", encoding="utf-8")
    c = TestClient(buat_app(get_db_fn=db_uji, buat_pipeline=PipelinePalsu, web_dir=tmp_path))
    r = c.get("/app/")
    assert r.status_code == 200 and "Notulen" in r.text and r.headers["content-type"].startswith("text/html")
    assert c.get("/app").status_code == 200                                    # dialihkan ke /app/
    assert "javascript" in c.get("/app/app.js").headers["content-type"]
    assert c.get("/").json()["web"] == "/app/"
    assert c.get("/rapat/R02").json()["id_rapat"] == "R02"                      # endpoint API tetap jalan
    galat(c.get("/app/tidak-ada.html"), 404, "TIDAK_DITEMUKAN")


def test_tanpa_folder_web(client, tmp_path):
    c = TestClient(buat_app(get_db_fn=db_uji, buat_pipeline=PipelinePalsu, web_dir=tmp_path / "tidak-ada"))
    galat(c.get("/app/"), 404, "TIDAK_DITEMUKAN")
    assert c.get("/").json()["web"] is None


def test_kesiapan_pemanasan(client):
    """Pemanasan jalan di thread pekerja saat server menyala; pipeline palsu tidak punya panaskan() -> langsung siap."""
    t0 = time.time()
    while time.time() - t0 < 10:
        d = client.get("/kesiapan").json()
        if d["pemanasan"]["status"] != "berjalan":
            break
        time.sleep(0.05)
    assert d["pemanasan"]["status"] == "siap" and isinstance(d["pemanasan"]["detik"], float)
    assert isinstance(d["antrean_kosong"], bool)
    c = TestClient(buat_app(get_db_fn=db_uji, buat_pipeline=PipelinePalsu, pemanasan=False))
    with c:
        assert c.get("/kesiapan").json()["pemanasan"]["status"] == "mati"
