"""Validasi unggahan: ukuran (middleware), ekstensi + tipe isi + header berkas, durasi (ffprobe), dan isian form."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.galat import GalatAPI, respons_galat

BATAS_BYTE = 100 * 1024 * 1024          # 100 MB
BATAS_DURASI_DETIK = 30 * 60            # 30 menit
EKSTENSI = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".flac": "audio/flac"}
MIME_DIIZINKAN = sorted(set(EKSTENSI.values()))
# tipe isi lain yang dikirim browser/OS untuk berkas audio yang sama
MIME_SETARA = {"audio/x-wav", "audio/wave", "audio/vnd.wave", "audio/mp3", "audio/x-m4a", "audio/aac", "audio/x-flac",
               "application/ogg", "audio/vorbis", "audio/opus", "application/octet-stream", ""}


def galat_tipe(tipe: str) -> GalatAPI:
    return GalatAPI(415, "TIPE_TIDAK_DIDUKUNG", "Tipe berkas tidak didukung. Gunakan WAV, MP3, M4A, OGG, atau FLAC.",
                    {"tipe": tipe, "diizinkan": MIME_DIIZINKAN})


def galat_besar(ukuran: int | None) -> GalatAPI:
    return GalatAPI(413, "BERKAS_TERLALU_BESAR", f"Ukuran berkas melebihi batas {BATAS_BYTE // (1024 * 1024)} MB.",
                    {"ukuran_byte": ukuran, "batas_byte": BATAS_BYTE})


class _TerlaluBesar(Exception):
    pass


class BatasUnggahMiddleware:
    """Middleware validasi ukuran untuk POST /rapat.

    Menolak lebih awal (413) kalau Content-Length > batas, dan menghitung byte yang benar-benar diterima kalau
    Content-Length tidak ada atau bohong, supaya berkas raksasa tidak sempat disimpan ke disk.
    """
    CADANGAN = 1024 * 1024            # ruang untuk field form & pembatas multipart

    def __init__(self, app: ASGIApp, path: str = "/rapat"):
        self.app, self.path = app, path

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"].rstrip("/") != self.path:
            return await self.app(scope, receive, send)
        batas = BATAS_BYTE + self.CADANGAN
        panjang = dict(scope["headers"]).get(b"content-length")
        if panjang is not None and panjang.isdigit() and int(panjang) > batas:
            return await respons_galat(galat_besar(int(panjang)))(scope, receive, send)

        diterima, mulai = 0, False

        async def terima() -> Message:
            nonlocal diterima
            pesan = await receive()
            if pesan["type"] == "http.request":
                diterima += len(pesan.get("body", b""))
                if diterima > batas:
                    raise _TerlaluBesar()
            return pesan

        async def kirim(pesan: Message):
            nonlocal mulai
            mulai = mulai or pesan["type"] == "http.response.start"
            await send(pesan)

        try:
            await self.app(scope, terima, kirim)
        except _TerlaluBesar:
            if not mulai:
                await respons_galat(galat_besar(diterima))(scope, receive, send)


# ---------------------------------------------------------------- berkas
def header_audio(kepala: bytes) -> bool:
    """Tanda tangan berkas (magic bytes) WAV / MP3 / M4A / OGG / FLAC."""
    return (kepala[:4] == b"RIFF" and kepala[8:12] == b"WAVE") or kepala[:3] == b"ID3" \
        or (len(kepala) > 1 and kepala[0] == 0xFF and kepala[1] & 0xE0 == 0xE0) \
        or kepala[4:8] == b"ftyp" or kepala[:4] == b"OggS" or kepala[:4] == b"fLaC"


def cek_tipe(nama: str, tipe_isi: str | None, kepala: bytes) -> str:
    """Ekstensi, tipe isi (MIME dari klien), dan header berkas harus audio yang didukung. Return ekstensi."""
    ext = Path(nama or "").suffix.lower()
    tipe = (tipe_isi or "").split(";")[0].strip().lower()
    if ext not in EKSTENSI:
        raise galat_tipe(tipe or ext or "tidak diketahui")
    if tipe not in MIME_DIIZINKAN and tipe not in MIME_SETARA:
        raise galat_tipe(tipe)
    if not header_audio(kepala):
        raise galat_tipe(f"isi berkas bukan audio ({ext})")
    return ext


def _ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if exe is None:
        raise GalatAPI(500, "KESALAHAN_SERVER", "Terjadi kesalahan di server.", {"jenis": "ffprobe tidak ditemukan"})
    return exe


def periksa_audio(path: Path) -> float:
    """ffprobe: harus ada aliran audio, tanpa video, durasi <= 30 menit. Return durasi (detik)."""
    try:
        r = subprocess.run([_ffprobe(), "-v", "error", "-show_entries", "format=duration:stream=codec_type:"
                            "stream_disposition=attached_pic", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=60)
        info = json.loads(r.stdout or "{}")
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        info = {}
    aliran = info.get("streams", [])
    if any(s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic") for s in aliran):
        raise galat_tipe("video")
    durasi = info.get("format", {}).get("duration")
    if not any(s.get("codec_type") == "audio" for s in aliran) or durasi in (None, "N/A"):
        raise GalatAPI(422, "AUDIO_TIDAK_TERBACA", "Berkas audio tidak bisa didekode.", {})
    durasi = float(durasi)
    if durasi <= 0:
        raise GalatAPI(422, "AUDIO_TIDAK_TERBACA", "Berkas audio kosong (durasi 0 detik).", {})
    if durasi > BATAS_DURASI_DETIK:
        raise GalatAPI(422, "DURASI_TERLALU_PANJANG",
                       f"Durasi audio {durasi / 60:.1f}".replace(".", ",") + f" menit melebihi batas {BATAS_DURASI_DETIK // 60} menit. "
                       "Potong rekamannya menjadi beberapa bagian lalu unggah satu per satu.",
                       {"durasi_detik": round(durasi, 1), "batas_detik": BATAS_DURASI_DETIK})
    return durasi


# ---------------------------------------------------------------- isian form & parameter
def galat_isian(field: str, nilai, **lain) -> GalatAPI:
    return GalatAPI(422, "VALIDASI_GAGAL", "Isian tidak valid.", {"field": field, "nilai": nilai, **lain})


def cek_tanggal(field: str, nilai: str | None) -> str | None:
    if nilai is None or nilai.strip() == "":
        return None
    nilai = nilai.strip()
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", nilai):
            raise ValueError
        date.fromisoformat(nilai)
    except ValueError:
        raise galat_isian(field, nilai, format="YYYY-MM-DD")
    return nilai


def cek_teks(field: str, nilai: str | None, maks: int) -> str | None:
    if nilai is None or nilai.strip() == "":
        return None
    nilai = nilai.strip()
    if len(nilai) > maks:
        raise galat_isian(field, nilai[:50] + "…", maks_karakter=maks)
    return nilai


def cek_url(field: str, nilai: str | None) -> str | None:
    nilai = cek_teks(field, nilai, 500)
    if nilai and not re.fullmatch(r"https?://\S+", nilai):
        raise galat_isian(field, nilai, format="http:// atau https://")
    return nilai
