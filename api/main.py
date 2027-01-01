"""API Notulen Rapat Otomatis (PDTT Kasus 7, tahap M3). Kontrak: docs/kontrak_api.md.

Jalankan dari folder proyek (MongoDB harus menyala: scripts\\mongo-nyala):
  python -m uvicorn api.main:app --port 8000
Dokumentasi interaktif: http://localhost:8000/docs
Kalau folder web/ ada, isinya disajikan di http://localhost:8000/app (satu server untuk demo).

Pengaturan dari .env (lihat .env.example): MONGODB_URI, CORS_ORIGIN_REGEX, WEB_DIR, PEMANASAN.
Saat menyala, server memuat model (Whisper, classifier, model topik) di latar belakang; statusnya di GET /kesiapan.
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from api import agregasi, validasi
from api.db import ROOT, get_db
from api.galat import GalatAPI, pasang_penangan
from api.pekerja import FOLDER_UNGGAHAN, Pekerja

# ---------------------------------------------------------------- log: satu baris per permintaan
FOLDER_LOG = ROOT / "outputs" / "logs"
log = logging.getLogger("notulen.api")


def siapkan_log() -> None:
    if log.handlers:
        return
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    FOLDER_LOG.mkdir(parents=True, exist_ok=True)
    for h in (logging.StreamHandler(), RotatingFileHandler(FOLDER_LOG / "api.log", maxBytes=2_000_000, backupCount=3,
                                                           encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False


# ---------------------------------------------------------------- pengaturan dari .env
CORS_BAWAAN = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"     # localhost / 127.0.0.1, port mana pun
WEB_BAWAAN = "web"


def pengaturan() -> dict:
    """CORS_ORIGIN_REGEX: pola origin yang boleh memanggil API dari browser (kosong = CORS mati).
    WEB_DIR: folder web yang disajikan di /app (relatif ke folder proyek; kosong = tidak disajikan).
    PEMANASAN: 1 (bawaan) = muat model saat server menyala; 0 = muat saat unggahan pertama."""
    load_dotenv(ROOT / ".env")
    return {"cors_origin_regex": os.environ.get("CORS_ORIGIN_REGEX", CORS_BAWAAN),
            "web_dir": os.environ.get("WEB_DIR", WEB_BAWAAN),
            "pemanasan": os.environ.get("PEMANASAN", "1").strip() not in ("0", "false", "tidak", "")}


def _config() -> dict:
    cfg = ROOT / "models" / "pipeline_config.json"
    return json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}


def _metode_ringkasan() -> str | None:
    """Label metode untuk rapat yang tidak menyimpan model.ringkasan, yaitu 14 rapat hasil notebook (impor_mongo).
    Notulen mereka dibuat notebook (summary_method_notebook), bukan metode aplikasi saat ini (summary_method).
    Rapat hasil unggahan selalu menyimpan metodenya sendiri."""
    cfg = _config()
    return cfg.get("summary_method_notebook") or cfg.get("summary_method")


def cek_kategori(nilai: str | None) -> str | None:
    nilai = validasi.cek_teks("kategori", nilai, 50)
    diizinkan = _config().get("labels") or []
    if nilai and diizinkan and nilai not in diizinkan:
        raise validasi.galat_isian("kategori", nilai, diizinkan=diizinkan)
    return nilai


def buat_app(get_db_fn=get_db, buat_pipeline=None, cors_origin_regex: str | None = None,
             web_dir: str | Path | None = None, pemanasan: bool | None = None) -> FastAPI:
    """get_db_fn & buat_pipeline bisa diganti saat pengujian (database uji, pipeline palsu).
    cors_origin_regex, web_dir & pemanasan: None = ambil dari .env (pengaturan())."""
    siapkan_log()
    atur = pengaturan()
    cors_origin_regex = atur["cors_origin_regex"] if cors_origin_regex is None else cors_origin_regex
    web_dir = atur["web_dir"] if web_dir is None else web_dir
    folder_web = (ROOT / web_dir) if web_dir else None
    pekerja = Pekerja(get_db_fn, buat_pipeline)
    pekerja.pemanasan_aktif = atur["pemanasan"] if pemanasan is None else pemanasan

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            n = pekerja.tandai_terputus()
            if n:
                log.warning("%d rapat dari sesi sebelumnya ditandai gagal (proses terputus)", n)
        except Exception:
            log.warning("MongoDB belum bisa dihubungi saat server menyala; API menjawab 503 sampai database siap")
        pekerja.mulai_thread()
        yield

    app = FastAPI(title="API Notulen Rapat Otomatis", version="1.0.0", lifespan=lifespan,
                  description="Unggah audio rapat → transkrip, kategori, topik, kata kunci, notulen. "
                              "Kontrak lengkap: docs/kontrak_api.md.")
    app.state.pekerja = pekerja
    pasang_penangan(app)

    @app.middleware("http")
    async def log_permintaan(request: Request, call_next):
        t0 = time.perf_counter()
        status = 500
        try:
            resp = await call_next(request)
            status = resp.status_code
            return resp
        finally:
            ukuran = request.headers.get("content-length")
            log.info("%s %s%s %d %.0fms%s", request.method, request.url.path,
                     f"?{request.url.query}" if request.url.query else "", status, (time.perf_counter() - t0) * 1000,
                     f" {int(ukuran) / 1e6:.1f}MB" if ukuran and ukuran.isdigit() and int(ukuran) > 100_000 else "")

    app.add_middleware(validasi.BatasUnggahMiddleware, path="/rapat")
    if cors_origin_regex:
        # Location dibuka supaya web bisa membaca tautan status dari respons 202 POST /rapat
        app.add_middleware(CORSMiddleware, allow_origin_regex=cors_origin_regex, allow_methods=["*"],
                           allow_headers=["*"], expose_headers=["Location"])
    app.state.cors_origin_regex = cors_origin_regex or None

    def db():
        return get_db_fn()

    # ------------------------------------------------------------ endpoint
    @app.post("/rapat", status_code=202, summary="Unggah audio rapat (diproses di latar belakang)")
    async def unggah_rapat(berkas: UploadFile | None = File(None, description="WAV/MP3/M4A/OGG/FLAC, maks. 100 MB, "
                                                                               "maks. 30 menit"),
                           judul: str | None = Form(None), tanggal: str | None = Form(None),
                           instansi_unit: str | None = Form(None), sumber_url: str | None = Form(None)):
        if berkas is None or not berkas.filename:
            raise GalatAPI(400, "BERKAS_KOSONG", "Pilih berkas audio rapat yang akan diunggah.", {"field": "berkas"})
        meta = {"judul": validasi.cek_teks("judul", judul, 200), "tanggal": validasi.cek_tanggal("tanggal", tanggal),
                "instansi_unit": validasi.cek_teks("instansi_unit", instansi_unit, 100),
                "sumber_url": validasi.cek_url("sumber_url", sumber_url)}
        kepala = await berkas.read(16)
        if not kepala:
            raise GalatAPI(400, "BERKAS_KOSONG", "Berkas yang diunggah kosong (0 byte).", {"field": "berkas"})
        ext = validasi.cek_tipe(berkas.filename, berkas.content_type, kepala)
        await berkas.seek(0)

        FOLDER_UNGGAHAN.mkdir(parents=True, exist_ok=True)
        tmp = FOLDER_UNGGAHAN / f"tmp_{uuid.uuid4().hex}{ext}"
        ukuran = 0
        try:
            with tmp.open("wb") as f:
                while blok := await berkas.read(1024 * 1024):
                    ukuran += len(blok)
                    if ukuran > validasi.BATAS_BYTE:
                        raise validasi.galat_besar(ukuran)
                    f.write(blok)
            durasi = await run_in_threadpool(validasi.periksa_audio, tmp)
            id_rapat = await run_in_threadpool(pekerja.id_baru)
            tujuan = tmp.with_name(f"{id_rapat}{ext}")
            tmp.replace(tujuan)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        info = {"nama": Path(berkas.filename).name, "ukuran_byte": ukuran, "durasi_detik": round(durasi, 1)}
        try:
            doc = await run_in_threadpool(pekerja.daftarkan, id_rapat, tujuan, meta, info)
        except BaseException:
            tujuan.unlink(missing_ok=True)
            raise
        status = agregasi.objek_status(db(), doc)
        isi = {k: status[k] for k in ("id_rapat", "status", "posisi_antrean", "perkiraan_selesai_detik", "berkas",
                                      "tautan_status", "dibuat_pada")}
        return JSONResponse(isi, status_code=202, headers={"Location": isi["tautan_status"]})

    @app.get("/rapat", summary="Cari dan daftar rapat")
    def daftar_rapat(q: str | None = Query(None, max_length=200), kategori: str | None = None,
                     dari: str | None = None, sampai: str | None = None,
                     halaman: int = Query(1, ge=1), per_halaman: int = Query(10, ge=1, le=50)):
        return agregasi.cari_rapat(db(), q, kategori=cek_kategori(kategori),
                                   dari=validasi.cek_tanggal("dari", dari), sampai=validasi.cek_tanggal("sampai", sampai),
                                   halaman=halaman, per_halaman=per_halaman)

    @app.get("/rapat/{id_rapat}", summary="Status proses atau hasil lengkap satu rapat")
    def ambil_rapat(id_rapat: str):
        hasil = agregasi.detail_rapat(db(), id_rapat, _metode_ringkasan())
        if hasil is None:
            raise GalatAPI(404, "RAPAT_TIDAK_DITEMUKAN", "Rapat dengan id tersebut tidak ada.", {"id_rapat": id_rapat})
        return hasil

    @app.get("/statistik/topik", summary="Data dashboard: topik, kategori, tren, rekomendasi")
    def statistik_topik(dari: str | None = None, sampai: str | None = None, kategori: str | None = None):
        return agregasi.statistik_topik(db(), dari=validasi.cek_tanggal("dari", dari),
                                        sampai=validasi.cek_tanggal("sampai", sampai),
                                        kategori=cek_kategori(kategori))

    @app.get("/kesiapan", summary="Status pemanasan model (siap menerima unggahan tanpa waktu muat model?)")
    def kesiapan():
        """status: mati (pemanasan tidak dinyalakan) | berjalan | siap | gagal. Unggahan tetap diterima saat
        pemanasan berjalan; prosesnya menunggu pemanasan selesai."""
        return {"pemanasan": dict(pekerja.pemanasan), "antrean_kosong": pekerja.kosong()}

    ada_web = folder_web is not None and folder_web.is_dir()
    if ada_web:
        # html=True: /app/ menyajikan index.html; dipasang terakhir supaya tidak menutupi endpoint API
        app.mount("/app", StaticFiles(directory=folder_web, html=True), name="web")
        log.info("folder web %s disajikan di /app", folder_web)

    @app.get("/", include_in_schema=False)
    def akar():
        return {"nama": app.title, "versi": app.version, "dokumentasi": "/docs", "web": "/app/" if ada_web else None,
                "endpoint": ["POST /rapat", "GET /rapat", "GET /rapat/{id_rapat}", "GET /statistik/topik",
                             "GET /kesiapan"]}

    return app


app = buat_app()
