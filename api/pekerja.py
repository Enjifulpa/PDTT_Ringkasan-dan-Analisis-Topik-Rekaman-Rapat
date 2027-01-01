"""Pemrosesan unggahan di latar belakang: satu antrean, satu rapat diproses dalam satu waktu (CPU).

Status tiap rapat disimpan di dokumen `meetings` (status, tahap, progres_persen, error), jadi GET /rapat/{id_rapat}
cukup membaca database. Kalau server dimatikan saat ada rapat antre/diproses, rapat itu ditandai gagal saat server
menyala lagi (berkasnya sudah dihapus), dan pengguna perlu mengunggah ulang.
"""
from __future__ import annotations

import logging
import queue
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pymongo.database import Database

from api.db import ROOT
from api.galat import GalatAPI
from src.inference import TAHAP

log = logging.getLogger("notulen.api")

FOLDER_UNGGAHAN = ROOT / "data" / "uploads"          # data/ tidak di-commit
FOLDER_KERJA = ROOT / "data" / "interim" / "api"
RTF_PERKIRAAN = 0.25          # Whisper small di CPU ±0,19× durasi audio (Bagian D.2); dibulatkan ke atas
OVERHEAD_DETIK = 30           # muat model, embedding, simpan
URUTAN_TAHAP = list(TAHAP)


def sekarang() -> datetime:
    return datetime.now(timezone.utc)


def perkiraan_detik(durasi_detik: float) -> int:
    return int(round(durasi_detik * RTF_PERKIRAAN + OVERHEAD_DETIK))


class Pekerja:
    def __init__(self, get_db: Callable[[], Database], buat_pipeline: Callable | None = None):
        self.get_db = get_db
        self._buat_pipeline = buat_pipeline
        self._pipeline = None
        self._antre: queue.Queue = queue.Queue()
        self._kunci_id = threading.Lock()
        self._thread: threading.Thread | None = None
        self.pemanasan_aktif = False
        self.pemanasan = {"status": "mati", "detik": None, "rincian": None, "error": None}

    # ------------------------------------------------------------ siklus hidup
    def mulai_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="pekerja-notulen", daemon=True)
            self._thread.start()

    def tandai_terputus(self) -> int:
        """Rapat antre/diproses dari sesi server sebelumnya tidak bisa dilanjutkan -> gagal."""
        g = GalatAPI(500, "PROSES_TERPUTUS", "Proses terhenti karena server dimulai ulang. Unggah ulang berkasnya.")
        r = self.get_db().meetings.update_many({"status": {"$in": ["antre", "diproses"]}},
                                               {"$set": {"status": "gagal", "error": g.isi(), "selesai_pada": sekarang()}})
        return r.modified_count

    def pipeline(self):
        if self._pipeline is None:
            if self._buat_pipeline is not None:
                self._pipeline = self._buat_pipeline()
            else:
                from src.inference import NotulenPipeline
                self._pipeline = NotulenPipeline(ROOT / "models", root=ROOT)
        return self._pipeline

    # ------------------------------------------------------------ antrean
    def id_baru(self) -> str:
        """U<YYYYMMDD>-<nomor urut 4 digit per hari>, mis. U20261222-0001."""
        awalan = f"U{datetime.now():%Y%m%d}-"              # tanggal lokal server
        with self._kunci_id:
            ada = [d["_id"] for d in self.get_db().meetings.find({"_id": {"$regex": f"^{re.escape(awalan)}"}}, {"_id": 1})]
            n = max([int(i.rsplit("-", 1)[1]) for i in ada] or [0]) + 1
            return f"{awalan}{n:04d}"

    def daftarkan(self, id_rapat: str, berkas: Path, meta: dict, info_berkas: dict) -> dict:
        """Simpan dokumen status `antre` lalu masukkan ke antrean."""
        doc = {"_id": id_rapat, "status": "antre", "tahap": None, "progres_persen": 0,
               "judul": meta.get("judul") or "", "tanggal": _tanggal(meta.get("tanggal")),
               "instansi_unit": meta.get("instansi_unit") or "",
               "sumber": {"url": meta.get("sumber_url") or "", "channel": "", "lisensi": ""},
               "durasi_detik": float(info_berkas["durasi_detik"]), "kategori_distribusi": {}, "topik_dominan": [],
               "berkas": info_berkas, "dibuat_pada": sekarang()}
        self.get_db().meetings.insert_one(doc)
        self._antre.put((id_rapat, berkas, meta))
        log.info("rapat %s masuk antrean (%.0f detik audio)", id_rapat, info_berkas["durasi_detik"])
        return doc

    def panaskan(self) -> None:
        """Muat pipeline dan modelnya sebelum unggahan pertama. Dijalankan di thread pekerja sebelum antrean dibaca,
        jadi unggahan yang datang selama pemanasan menunggu di antrean (tidak ada pemuatan ganda)."""
        self.pemanasan.update(status="berjalan", error=None)
        t0 = time.perf_counter()
        try:
            p = self.pipeline()
            rincian = p.panaskan() if hasattr(p, "panaskan") else {}
            self.pemanasan.update(status="siap", detik=round(time.perf_counter() - t0, 1), rincian=rincian)
            log.info("pemanasan selesai dalam %.1f detik %s", time.perf_counter() - t0, rincian)
        except Exception as e:                    # server tetap jalan; model dimuat saat unggahan pertama
            self.pemanasan.update(status="gagal", detik=round(time.perf_counter() - t0, 1),
                                  error=type(e).__name__)
            log.exception("pemanasan gagal")

    def _loop(self) -> None:
        if self.pemanasan_aktif:
            self.panaskan()
        while True:
            id_rapat, berkas, meta = self._antre.get()
            try:
                self.proses(id_rapat, berkas, meta)
            except Exception:                      # pengaman terakhir: thread pekerja tidak boleh mati
                log.exception("pekerja gagal memproses %s", id_rapat)
            finally:
                self._antre.task_done()

    def kosong(self) -> bool:
        return self._antre.unfinished_tasks == 0

    # ------------------------------------------------------------ proses satu rapat
    def proses(self, id_rapat: str, berkas: Path, meta: dict) -> None:
        db = self.get_db()
        t0 = time.perf_counter()
        terakhir = {"tahap": None, "persen": -1}

        def progres(tahap: str, persen: int):
            if (tahap, persen) == (terakhir["tahap"], terakhir["persen"]):
                return
            terakhir.update(tahap=tahap, persen=persen)
            db.meetings.update_one({"_id": id_rapat}, {"$set": {"status": "diproses", "tahap": tahap,
                                                                "progres_persen": persen}})

        db.meetings.update_one({"_id": id_rapat}, {"$set": {"status": "diproses", "tahap": URUTAN_TAHAP[0],
                                                            "progres_persen": 0, "mulai_diproses": sekarang()}})
        kerja = FOLDER_KERJA / id_rapat
        try:
            hasil = self.pipeline().run(berkas, id_rapat=id_rapat, meta={"id_rapat": id_rapat, **meta},
                                        work_dir=kerja, progres=progres)
            progres("simpan", TAHAP["simpan"][0])
            lama = db.meetings.find_one({"_id": id_rapat}, {"berkas": 1, "dibuat_pada": 1, "mulai_diproses": 1})
            m = hasil["meeting"] | {"status": "selesai", "tahap": None, "progres_persen": 100,
                                    "berkas": lama["berkas"], "dibuat_pada": lama["dibuat_pada"],
                                    "mulai_diproses": lama.get("mulai_diproses"), "selesai_pada": sekarang(),
                                    "waktu_proses_detik": round(time.perf_counter() - t0, 1)}
            m["tanggal"] = _tanggal(meta.get("tanggal"))
            db.segments.delete_many({"id_rapat": id_rapat})
            if hasil["segments"]:
                db.segments.insert_many(hasil["segments"])
            db.meetings.replace_one({"_id": id_rapat}, m)
            log.info("rapat %s selesai: %d segmen, %.0f detik", id_rapat, len(hasil["segments"]),
                     time.perf_counter() - t0)
        except Exception as e:
            g = e if isinstance(e, GalatAPI) else _galat_proses(e)
            db.meetings.update_one({"_id": id_rapat}, {"$set": {"status": "gagal", "error": g.isi(),
                                                                "selesai_pada": sekarang()}})
            log.warning("rapat %s gagal di tahap %s: %s", id_rapat, terakhir["tahap"], type(e).__name__)
        finally:
            berkas.unlink(missing_ok=True)                 # audio unggahan tidak disimpan setelah diproses
            shutil.rmtree(kerja, ignore_errors=True)


def _galat_proses(e: Exception) -> GalatAPI:
    teks = f"{type(e).__name__} {e}".lower()
    if any(k in teks for k in ("ffmpeg", "decode", "soundfile", "libsndfile", "invalid data", "audio")):
        return GalatAPI(422, "AUDIO_TIDAK_TERBACA", "Berkas audio tidak bisa didekode.", {"jenis": type(e).__name__})
    return GalatAPI(500, "KESALAHAN_SERVER", "Terjadi kesalahan saat memproses rapat.", {"jenis": type(e).__name__})


def _tanggal(s: str | None):
    if not s:
        return None
    d = datetime.fromisoformat(s)
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
