"""Unduh audio rapat dari YouTube berdasarkan data/raw/sources.csv.

Alur per baris sources.csv:
  1. unduh HANYA audio utuh (yt-dlp, kualitas rendah sudah cukup) ke data/interim/downloads/
  2. tentukan potongan:
       - mulai DAN selesai terisi  -> dipakai apa adanya            (metode_potong = manual)
       - hanya mulai terisi        -> selesai = mulai + 20 menit     (metode_potong = manual)
       - keduanya kosong           -> pilih otomatis                 (metode_potong = otomatis):
           a. deteksi awal bicara berkelanjutan dengan VAD Silero (lewati layar tunggu/musik/hening)
           b. mulai = awal bicara + 10 menit (lewati doa/sambutan), selesai = mulai + 20 menit
           c. kalau video terlalu pendek, potongan digeser mundur agar tetap 20 menit & tidak lewat akhir video
  3. potong ke WAV 16 kHz mono -> data/raw/audio/<id_rapat>.wav
  4. klip pratinjau 15 detik dari awal potongan -> data/interim/preview/<id_rapat>.wav
  5. hapus audio utuh (yang disimpan hanya WAV potongan)
  6. tulis/perbarui satu baris di data/raw/metadata.csv (termasuk mulai, selesai, metode_potong, awal_bicara)

Sifat:
  - cache: kalau <id_rapat>.wav sudah ada, baris dilewati (pakai --force untuk memproses ulang;
    karena audio utuh dihapus, --force mengunduh ulang). --keep-download menyimpan audio utuh.
  - baris yang id_rapat-nya diawali "CONTOH" atau url-nya kosong diabaikan.
  - satu video gagal tidak menghentikan video lain; ringkasan kegagalan dicetak di akhir.

Cara pakai (dari root proyek, venv aktif):
  python src/download_audio.py                 # proses semua baris
  python src/download_audio.py --only R01 R02  # hanya id tertentu
  python src/download_audio.py --force         # timpa WAV yang sudah ada
  python src/download_audio.py --cookies-from-browser chrome   # kalau YouTube minta login
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):                       # dijalankan sebagai skrip: python src/download_audio.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.quality import audio_berulang, total_detik  # noqa: E402
from src.utils import baris_cadangan, format_waktu, parse_waktu, read_csv_flexible  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LISENSI = "Lisensi Standar YouTube, digunakan untuk keperluan akademik"
SAMPLE_RATE = 16000
DURASI_MINIMAL = 5 * 60   # syarat tugas: minimal 5 menit per rekaman
# pemilihan potongan otomatis
LEWATI_PEMBUKAAN = 10 * 60   # detik setelah awal bicara (doa, sambutan)
PANJANG_POTONGAN = 20 * 60   # detik
PRATINJAU = 15               # detik
VAD_JENDELA = 60             # "bicara berkelanjutan" = >= VAD_RASIO bicara dalam jendela 60 detik
VAD_RASIO = 0.6
VAD_BLOK = 10 * 60           # audio dipindai per blok 10 menit (hemat memori)
VAD_MAKS = 90 * 60           # batas pemindaian dari awal video

KOLOM_SOURCES = ["id_rapat", "judul", "channel", "url", "tanggal_rapat", "mulai", "selesai", "catatan"]
KOLOM_METADATA = ["id_rapat", "judul", "tanggal", "instansi_unit", "channel", "sumber_url",
                  "mulai", "selesai", "metode_potong", "awal_bicara", "durasi_video", "durasi_detik",
                  "file_audio", "file_pratinjau", "sumber_rekaman", "dikecualikan", "alasan_dikecualikan",
                  "lisensi", "catatan", "diproses_pada", "perbaikan_transkrip"]
# kolom deskriptif: hanya diisi kalau masih kosong, supaya editan manual di metadata.csv tidak tertimpa
# sumber_rekaman diisi manual (hasil dengar): feed_langsung / zoom / mic_kamera
# perbaikan_transkrip diisi src/tambal_transkrip.py
# dikecualikan = "ya" -> rapat tidak dipakai di notebook (file audio dan transkripnya tetap disimpan)
KOLOM_DESKRIPTIF = ["judul", "tanggal", "instansi_unit", "channel", "catatan", "sumber_rekaman",
                    "dikecualikan", "alasan_dikecualikan", "perbaikan_transkrip"]


def cek_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        sys.exit("ffmpeg tidak ditemukan di PATH. Pasang ffmpeg lalu buka ulang terminal.")
    return exe


def baris_valid(row: pd.Series) -> bool:
    id_rapat, url = row["id_rapat"], row["url"]
    if not id_rapat or id_rapat.upper().startswith("CONTOH") or not url:
        return False
    if not re.fullmatch(r"[A-Za-z0-9_-]+", id_rapat):
        raise ValueError(f"id_rapat {id_rapat!r} hanya boleh huruf, angka, '_' atau '-'")
    return True


def cari_unduhan(folder: Path, id_rapat: str) -> Path | None:
    """Audio utuh yang sudah pernah diunduh (bukan file .part yang belum selesai)."""
    for p in sorted(folder.glob(f"{id_rapat}.*")):
        if p.suffix not in {".part", ".ytdl", ".json"}:
            return p
    return None


def unduh_audio(url: str, id_rapat: str, folder: Path, cookies_browser: str | None) -> tuple[Path, dict]:
    import yt_dlp

    opsi = {
        # hanya audio, bitrate rendah (cukup untuk 16 kHz mono & unduhan lebih cepat)
        "format": "bestaudio[abr<=80]/worstaudio/bestaudio/best",
        "outtmpl": str(folder / f"{id_rapat}.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "noprogress": False,
        # YouTube kini butuh runtime JavaScript; Deno dipakai kalau ada, kalau tidak Node.js
        "js_runtimes": {"deno": {"path": None}, "node": {"path": None}},
    }
    if cookies_browser:
        opsi["cookiesfrombrowser"] = (cookies_browser,)
    with yt_dlp.YoutubeDL(opsi) as ydl:
        info = ydl.extract_info(url, download=True)
    path = Path(info["requested_downloads"][0]["filepath"])
    return path, info


def info_saja(url: str, cookies_browser: str | None) -> dict:
    """Ambil judul/channel/tanggal unggah tanpa mengunduh (dipakai saat audio utuh sudah di cache)."""
    import yt_dlp
    opsi = {"quiet": True, "skip_download": True, "noplaylist": True,
            "js_runtimes": {"deno": {"path": None}, "node": {"path": None}}}
    if cookies_browser:
        opsi["cookiesfrombrowser"] = (cookies_browser,)
    with yt_dlp.YoutubeDL(opsi) as ydl:
        return ydl.extract_info(url, download=False)


def potong_ke_wav(sumber: Path, tujuan: Path, mulai: float | None, selesai: float | None) -> None:
    """Potong [mulai, selesai] lalu simpan WAV PCM 16-bit, 16 kHz, mono."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if mulai:
        cmd += ["-ss", f"{mulai:.3f}"]
    if selesai is not None:
        cmd += ["-t", f"{selesai - (mulai or 0):.3f}"]   # -t = durasi potongan
    sementara = tujuan.with_suffix(".tmp.wav")
    cmd += ["-i", str(sumber), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(sementara)]
    subprocess.run(cmd, check=True)
    sementara.replace(tujuan)   # rename di akhir: file setengah jadi tidak pernah dianggap cache


def durasi_wav(path: Path) -> float:
    import soundfile as sf
    return sf.info(str(path)).duration


def durasi_media(path: Path) -> float:
    """Durasi file audio apa pun (ffprobe)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def baca_blok(path: Path, mulai: float, durasi: float):
    """Decode [mulai, mulai+durasi] ke float32 16 kHz mono tanpa membuat file."""
    import numpy as np
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{mulai:.3f}", "-t", f"{durasi:.3f}",
           "-i", str(path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def deteksi_awal_bicara(path: Path, durasi_total: float) -> float | None:
    """Detik pertama saat bicara berkelanjutan dimulai (VAD Silero dari faster-whisper).

    Audio dipindai per blok 10 menit (blok saling tumpang 60 detik). Setiap detik ditandai bicara/tidak; awal
    bicara = detik bicara pertama yang 60 detik berikutnya berisi >= 60% bicara. Musik/layar tunggu/hening
    di awal siaran pun terlewati. None kalau tidak ditemukan dalam 90 menit pertama.
    """
    import numpy as np
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    opsi = VadOptions(threshold=0.5, min_silence_duration_ms=1000, speech_pad_ms=200)
    batas = min(durasi_total, VAD_MAKS)
    mask = np.zeros(int(np.ceil(batas)) + VAD_JENDELA + 1, dtype=bool)
    awal_blok = 0.0
    while awal_blok < batas:
        panjang = min(VAD_BLOK + VAD_JENDELA, durasi_total - awal_blok)
        y = baca_blok(path, awal_blok, panjang)
        for ts in get_speech_timestamps(y, opsi, sampling_rate=SAMPLE_RATE):
            a = int(awal_blok + ts["start"] / SAMPLE_RATE)
            b = int(np.ceil(awal_blok + ts["end"] / SAMPLE_RATE))
            mask[a:min(b, len(mask))] = True
        # cek jendela yang sudah lengkap terpindai
        sampai = int(min(awal_blok + panjang, batas)) - VAD_JENDELA
        for t in range(int(awal_blok), max(sampai, int(awal_blok)) + 1):
            if mask[t] and mask[t:t + VAD_JENDELA].mean() >= VAD_RASIO:
                return float(t)
        awal_blok += VAD_BLOK
    return None


def pilih_potongan(mulai: float | None, selesai: float | None, durasi_total: float,
                   awal_bicara: float | None = None) -> tuple[float, float, str]:
    """(mulai, selesai, metode_potong). Lihat docstring modul untuk aturannya."""
    if mulai is not None and selesai is not None:
        return mulai, min(selesai, durasi_total), "manual"
    if mulai is not None:
        return mulai, min(mulai + PANJANG_POTONGAN, durasi_total), "manual"
    if selesai is not None:
        return max(0.0, selesai - PANJANG_POTONGAN), selesai, "manual"
    m = (awal_bicara or 0.0) + LEWATI_PEMBUKAAN
    s = m + PANJANG_POTONGAN
    if s > durasi_total:                       # video terlalu pendek -> geser mundur
        s = durasi_total
        m = max(0.0, s - PANJANG_POTONGAN)
    return m, s, "otomatis"


def buat_pratinjau(wav: Path, tujuan: Path, detik: float = PRATINJAU) -> None:
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-t", f"{detik}", "-i", str(wav),
                    "-c:a", "pcm_s16le", str(tujuan)], check=True)


def tanggal_unggah(info: dict) -> str:
    d = info.get("upload_date") or ""
    return f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else ""


def muat_metadata(path: Path) -> pd.DataFrame:
    if path.exists():
        df = read_csv_flexible(path)
        for k in KOLOM_METADATA:
            if k not in df.columns:
                df[k] = ""
        return df[KOLOM_METADATA]
    return pd.DataFrame(columns=KOLOM_METADATA)


def upsert_metadata(meta: pd.DataFrame, baris: dict) -> pd.DataFrame:
    if (meta["id_rapat"] == baris["id_rapat"]).any():
        i = meta.index[meta["id_rapat"] == baris["id_rapat"]][0]
        for k, v in baris.items():
            if k in KOLOM_DESKRIPTIF and str(meta.at[i, k]).strip():
                continue                       # jangan timpa isian manual
            meta.at[i, k] = v
        return meta
    return pd.concat([meta, pd.DataFrame([baris])], ignore_index=True)


def proses_baris(row: pd.Series, args, folder_unduh: Path, meta: pd.DataFrame) -> pd.DataFrame:
    id_rapat = row["id_rapat"]
    wav = args.audio_dir / f"{id_rapat}.wav"
    pratinjau = args.preview_dir / f"{id_rapat}.wav"
    mulai_src, selesai_src = parse_waktu(row["mulai"]), parse_waktu(row["selesai"])
    if mulai_src is not None and selesai_src is not None and selesai_src <= mulai_src:
        raise ValueError(f"selesai ({row['selesai']}) harus lebih besar dari mulai ({row['mulai']})")

    if wav.exists() and not args.force:
        print(f"  [cache] {wav.name} sudah ada, dilewati")
        if not pratinjau.exists():
            buat_pratinjau(wav, pratinjau)
        if (meta["id_rapat"] == id_rapat).any():
            return meta                        # metadata sudah tercatat
        raise RuntimeError(f"{wav.name} ada tetapi tidak tercatat di metadata.csv; jalankan dengan --only "
                           f"{id_rapat} --force")

    unduhan = cari_unduhan(folder_unduh, id_rapat)
    info: dict = {}
    if unduhan is None or args.force_download:
        print("  mengunduh audio utuh ...")
        unduhan, info = unduh_audio(row["url"], id_rapat, folder_unduh, args.cookies_from_browser)
    else:
        print(f"  [cache] audio utuh {unduhan.name} sudah ada")
    durasi_total = durasi_media(unduhan)
    print(f"  durasi video {format_waktu(durasi_total)}")

    awal_bicara = None
    if mulai_src is None and selesai_src is None:
        print("  mencari awal bicara (VAD) ...")
        awal_bicara = deteksi_awal_bicara(unduhan, durasi_total)
        if awal_bicara is None:
            print("  PERINGATAN: bicara berkelanjutan tidak ditemukan di 90 menit pertama; dihitung dari 00:00:00")
        else:
            print(f"  awal bicara {format_waktu(awal_bicara)}")
    mulai, selesai, metode = pilih_potongan(mulai_src, selesai_src, durasi_total, awal_bicara)
    if mulai >= durasi_total:
        raise ValueError(f"mulai {format_waktu(mulai)} melewati akhir video ({format_waktu(durasi_total)})")

    print(f"  memotong {format_waktu(mulai)} – {format_waktu(selesai)} ({metode}) -> {wav.name}")
    potong_ke_wav(unduhan, wav, mulai, selesai)
    buat_pratinjau(wav, pratinjau)
    ulang = audio_berulang(wav, durasi_wav(wav))
    if ulang:                                  # tanda paket berita/kompilasi, bukan rekaman rapat utuh
        detik = total_detik([(u["start"], u["end"]) for u in ulang])
        print(f"  PERINGATAN: {detik:.0f} detik audio di potongan ini adalah putaran ulang. Kemungkinan paket "
              "berita/kompilasi, bukan rapat utuh. Dengarkan dulu sebelum ditranskripsi.")
    if not args.keep_download:
        unduhan.unlink()                       # simpan hanya WAV potongan

    if not info:
        try:
            info = info_saja(row["url"], args.cookies_from_browser)
        except Exception as e:                 # metadata YouTube opsional; jangan gagalkan baris
            print(f"  (info YouTube tidak terambil: {e})")
            info = {}

    durasi = durasi_wav(wav)
    if durasi < DURASI_MINIMAL:
        print(f"  PERINGATAN: durasi {format_waktu(durasi)} < 5 menit (syarat tugas)")
    channel = row.get("channel", "") or info.get("channel") or info.get("uploader") or ""

    def rel(p: Path) -> str:
        return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)

    return upsert_metadata(meta, {
        "id_rapat": id_rapat,
        "judul": row.get("judul", "") or info.get("title", ""),
        "tanggal": row.get("tanggal_rapat", "") or tanggal_unggah(info),
        "instansi_unit": channel,
        "channel": channel,
        "sumber_url": row["url"],
        "mulai": format_waktu(mulai),
        "selesai": format_waktu(selesai),
        "metode_potong": metode,
        "awal_bicara": format_waktu(awal_bicara) if awal_bicara is not None else "",
        "durasi_video": format_waktu(durasi_total),
        "durasi_detik": f"{durasi:.1f}",
        "file_audio": rel(wav),
        "file_pratinjau": rel(pratinjau),
        "lisensi": LISENSI,
        "catatan": row.get("catatan", ""),
        "diproses_pada": datetime.now().isoformat(timespec="seconds"),
    })


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, default=ROOT / "data/raw/sources.csv")
    ap.add_argument("--audio-dir", type=Path, default=ROOT / "data/raw/audio")
    ap.add_argument("--metadata", type=Path, default=ROOT / "data/raw/metadata.csv")
    ap.add_argument("--download-dir", type=Path, default=ROOT / "data/interim/downloads")
    ap.add_argument("--preview-dir", type=Path, default=ROOT / "data/interim/preview")
    ap.add_argument("--keep-download", action="store_true", help="jangan hapus audio utuh setelah dipotong")
    ap.add_argument("--only", nargs="*", help="proses id_rapat tertentu saja")
    ap.add_argument("--force", action="store_true", help="proses ulang walau WAV sudah ada (mengunduh ulang)")
    ap.add_argument("--force-download", action="store_true", help="unduh ulang walau audio utuh sudah ada")
    ap.add_argument("--cookies-from-browser", default=None, help="mis. chrome / edge / firefox")
    args = ap.parse_args(argv)

    cek_ffmpeg()
    if not args.sources.exists():
        sys.exit(f"Tidak ada {args.sources}")
    src = read_csv_flexible(args.sources)
    kurang = [k for k in KOLOM_SOURCES if k not in src.columns]
    if kurang:
        sys.exit(f"Kolom berikut tidak ada di sources.csv: {kurang}")

    args.audio_dir.mkdir(parents=True, exist_ok=True)
    args.download_dir.mkdir(parents=True, exist_ok=True)
    meta = muat_metadata(args.metadata)

    berhasil, gagal, dilewati = [], [], 0
    for _, row in src.iterrows():
        try:
            if not baris_valid(row):
                dilewati += 1
                continue
        except ValueError as e:
            gagal.append((row["id_rapat"], str(e)))
            continue
        if args.only and row["id_rapat"] not in args.only:
            continue
        if baris_cadangan(row["catatan"]) and not args.only:   # cadangan hanya diproses kalau diminta lewat --only
            print(f"\n== {row['id_rapat']}: cadangan, tidak diunduh")
            continue
        print(f"\n== {row['id_rapat']}: {row['judul'] or row['url']}")
        try:
            meta = proses_baris(row, args, args.download_dir, meta)
            berhasil.append(row["id_rapat"])
        except Exception as e:                 # satu video gagal -> catat, lanjut ke video berikutnya
            print(f"  GAGAL: {e}")
            gagal.append((row["id_rapat"], str(e).splitlines()[0][:200]))
        finally:
            args.metadata.parent.mkdir(parents=True, exist_ok=True)
            meta.sort_values("id_rapat").to_csv(args.metadata, index=False, encoding="utf-8-sig")

    print(f"\nSelesai: {len(berhasil)} berhasil, {len(gagal)} gagal, {dilewati} baris contoh/kosong dilewati.")
    for id_rapat, pesan in gagal:
        print(f"  - {id_rapat}: {pesan}")
    print(f"Metadata: {args.metadata}")
    ringkas = meta[meta["id_rapat"].isin(berhasil)][["id_rapat", "mulai", "selesai", "metode_potong",
                                                     "awal_bicara", "durasi_video", "durasi_detik"]]
    if len(ringkas):
        print(ringkas.sort_values("id_rapat").to_string(index=False))
    return 1 if gagal else 0


if __name__ == "__main__":
    sys.exit(main())
