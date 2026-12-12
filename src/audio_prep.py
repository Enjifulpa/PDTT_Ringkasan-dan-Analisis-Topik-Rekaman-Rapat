"""Bagian B–C: inventaris dan preprocessing audio.

Varian preprocessing yang dibandingkan (Bagian C, dievaluasi lewat WER di Bagian D):
  mentah : WAV 16 kHz mono hasil download_audio.py, tanpa olahan (pembanding)
  a      : normalisasi loudness EBU R128 -> -23 LUFS (ITU-R BS.1770, gain linear) + limiter puncak -2 dBFS
  b      : a + high-pass 90 Hz + low-pass 7,5 kHz
  c      : b + kompresi dinamis ringan (acompressor -24 dBFS, rasio 3:1) sebelum normalisasi
  d      : b + noise reduction spectral gating (noisereduce, stationary) — hanya untuk rekaman mic_kamera
Tidak ada trimming: potongan sudah dipilih di tengah rapat, jadi timestamp tetap = posisi di file raw.

Fungsi lama (highpass/trim/normalize_loudness RMS, preprocess_audio) dipertahankan untuk kompatibilitas.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

SR = 16000
EKSTENSI_AUDIO = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".opus", ".aac"}


def list_audio(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EKSTENSI_AUDIO and not p.name.endswith(".tmp.wav"))


def audio_info(path: Path) -> dict:
    """Durasi, sample rate, jumlah channel, ukuran file — tanpa memuat seluruh audio."""
    try:
        info = sf.info(str(path))
        durasi, sr, ch = info.duration, info.samplerate, info.channels
    except Exception:                       # mis. .m4a: soundfile tidak bisa, pakai librosa (butuh ffmpeg)
        y, sr = librosa.load(str(path), sr=None, mono=False)
        ch = 1 if y.ndim == 1 else y.shape[0]
        durasi = y.shape[-1] / sr
    return {"file": path.name, "id_rapat": path.stem, "durasi_detik": round(durasi, 1),
            "durasi_menit": round(durasi / 60, 2), "sample_rate": sr, "channel": ch,
            "ukuran_mb": round(path.stat().st_size / 1e6, 2)}


def load_audio(path: Path, sr: int | None = SR, mono: bool = True) -> tuple[np.ndarray, int]:
    y, sr_asli = librosa.load(str(path), sr=sr, mono=mono)
    return y.astype(np.float32), sr_asli


# ---------------------------------------------------------------- ukuran kualitas
def dbfs(y: np.ndarray) -> float:
    """Loudness RMS dalam dBFS (0 dBFS = skala penuh)."""
    rms = np.sqrt(np.mean(np.square(y))) if y.size else 0.0
    return float(20 * np.log10(max(rms, 1e-10)))


def silence_ratio(y: np.ndarray, top_db: float = 35) -> float:
    """Porsi sampel yang dianggap hening (lebih dari top_db di bawah puncak)."""
    if y.size == 0:
        return 1.0
    intervals = librosa.effects.split(y, top_db=top_db)
    bersuara = sum(e - s for s, e in intervals)
    return float(1 - bersuara / len(y))


def quality_stats(y: np.ndarray, sr: int, label: str) -> dict:
    return {"versi": label, "durasi_detik": round(len(y) / sr, 1), "sample_rate": sr,
            "rms_dbfs": round(dbfs(y), 2), "peak_dbfs": round(20 * np.log10(max(np.abs(y).max(), 1e-10)), 2),
            "porsi_hening": round(silence_ratio(y), 3)}


# ---------------------------------------------------------------- langkah preprocessing
def highpass(y: np.ndarray, sr: int, cutoff: float = 80.0) -> np.ndarray:
    sos = butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def trim_silence(y: np.ndarray, top_db: float = 35) -> tuple[np.ndarray, int]:
    """Kembalikan audio yang sudah dipotong dan indeks sampel awalnya (offset)."""
    y_trim, (awal, _) = librosa.effects.trim(y, top_db=top_db)
    return y_trim, int(awal)


def normalize_loudness(y: np.ndarray, target_dbfs: float = -20.0, peak_max_dbfs: float = -1.0) -> np.ndarray:
    gain = 10 ** ((target_dbfs - dbfs(y)) / 20)
    y = y * gain
    peak_max = 10 ** (peak_max_dbfs / 20)
    peak = np.abs(y).max() if y.size else 0
    if peak > peak_max:                     # cegah clipping
        y = y * (peak_max / peak)
    return y.astype(np.float32)


def preprocess_audio(y: np.ndarray, sr: int, use_highpass: bool = True, trim: bool = True,
                     top_db: float = 35, target_dbfs: float = -20.0) -> tuple[np.ndarray, float]:
    """Jalankan seluruh langkah. Kembalikan (audio_bersih, offset_awal_detik).

    offset_awal_detik = panjang hening yang dibuang di awal. Timestamp transkrip ditambah offset ini
    supaya tetap cocok dengan posisi di file data/raw/audio/ (yang dipakai saat membuat transkrip manual).
    """
    if use_highpass:
        y = highpass(y, sr)
    awal = 0
    if trim:
        y, awal = trim_silence(y, top_db=top_db)
    return normalize_loudness(y, target_dbfs=target_dbfs), awal / sr


def preprocess_file(src: Path, dst: Path, **kwargs) -> dict:
    """Proses satu file dan simpan WAV 16 kHz mono ke dst (ditimpa hanya kalau belum ada)."""
    y0, sr0 = load_audio(src, sr=None, mono=False)
    ch = 1 if y0.ndim == 1 else y0.shape[0]
    y_mono16, _ = load_audio(src, sr=SR, mono=True)
    sebelum = quality_stats(y_mono16, SR, "sebelum")
    sebelum.update(sample_rate=sr0, channel=ch)
    y1, offset = preprocess_audio(y_mono16, SR, **kwargs)    # murah (beberapa detik), offset selalu dihitung
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), y1, SR, subtype="PCM_16")
    sesudah = quality_stats(y1, SR, "sesudah")
    sesudah["channel"] = 1
    return {"id_rapat": src.stem, "offset_awal_detik": round(offset, 3), "sebelum": sebelum, "sesudah": sesudah}


def cut_clip(src: Path, dst: Path, mulai: float, selesai: float, **kwargs) -> Path:
    """Potong klip [mulai, selesai] detik dari audio raw, lalu preprocessing tanpa trimming
    (supaya posisi klip tetap sama dengan transkrip manual). Dipakai untuk evaluasi WER. Cache."""
    if not dst.exists():
        y, sr = load_audio(src, sr=SR)
        klip, _ = preprocess_audio(y[int(mulai * sr):int(selesai * sr)], sr, trim=False, **kwargs)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), klip, sr, subtype="PCM_16")
    return dst


# ---------------------------------------------------------------- varian preprocessing (Bagian C)
TARGET_LUFS = -23.0                 # EBU R128 (loudness terintegrasi, ITU-R BS.1770 dengan gating)
BATAS_PUNCAK_DBFS = -2.0            # limiter puncak sesudah normalisasi -> tidak ada clipping
HIGHPASS_HZ, LOWPASS_HZ = 90, 7500
# kompresor ringan: threshold 0,063 (= -24 dBFS), rasio 3:1, attack 20 ms, release 250 ms
KOMPRESOR = "acompressor=threshold=0.063:ratio=3:attack=20:release=250"
NR_PROP_DECREASE = 0.75             # noisereduce: seberapa banyak noise dikurangi (1 = sepenuhnya)
AMBANG_CLIP = 0.999                 # |sampel| >= ini dianggap menyentuh skala penuh (clipping)

_BANDPASS = f"highpass=f={HIGHPASS_HZ}:poles=2,lowpass=f={LOWPASS_HZ}:poles=2"
FILTER_VARIAN = {"a": "", "b": _BANDPASS, "c": f"{_BANDPASS},{KOMPRESOR}", "d": _BANDPASS}
VARIAN_AUDIO = {
    "mentah": "tanpa preprocessing (pembanding)",
    "a": "EBU R128 -23 LUFS + limiter -2 dBFS",
    "b": "a + high-pass 90 Hz + low-pass 7,5 kHz",
    "c": "b + kompresi dinamis ringan (3:1, -24 dBFS)",
    "d": f"b + noise reduction spectral gating (stationary, prop_decrease {NR_PROP_DECREASE})",
}


def decode_ffmpeg(src: Path, af: str = "") -> np.ndarray:
    """Decode audio (opsional lewat filter ffmpeg) ke float32 16 kHz mono, tanpa file sementara."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    if af:
        cmd += ["-af", af]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).copy()


def loudness_lufs(y: np.ndarray, sr: int = SR) -> float:
    """Loudness terintegrasi (LUFS) menurut ITU-R BS.1770-4 / EBU R128."""
    import pyloudnorm as pyln
    return float(pyln.Meter(sr).integrated_loudness(y.astype(np.float64)))


def peak_limiter(y: np.ndarray, limit_dbfs: float = BATAS_PUNCAK_DBFS, sr: int = SR,
                 lookahead_ms: float = 5.0) -> tuple[np.ndarray, float]:
    """Limiter puncak sederhana dengan lookahead: gain diturunkan mulus HANYA di sekitar puncak yang melewati
    batas, sehingga tidak ada sampel > limit (tanpa clipping keras). Return (audio, porsi sampel yang dilimit)."""
    limit = 10 ** (limit_dbfs / 20)
    g = np.minimum(1.0, limit / np.maximum(np.abs(y), 1e-9))
    if g.min() >= 1.0:
        return y, 0.0
    w = max(1, int(sr * lookahead_ms / 1000))
    g = minimum_filter1d(g, size=2 * w + 1)        # gain minimum di sekitar tiap puncak
    g = uniform_filter1d(g, size=w)                 # haluskan (tetap <= gain yang dibutuhkan)
    out = np.clip(y * g, -limit, limit).astype(np.float32)
    return out, float(np.mean(g < 0.999))


def clipping_stats(y: np.ndarray, ambang: float = AMBANG_CLIP) -> dict:
    """Sampel yang menyentuh skala penuh & jumlah kejadian clipping (>= 2 sampel berturut-turut)."""
    c = np.abs(y) >= ambang
    n = int(c.sum())
    if n == 0:
        return {"sampel_clip": 0, "porsi_clip_ppm": 0.0, "kejadian_clip": 0}
    d = np.diff(np.concatenate([[0], c.astype(np.int8), [0]]))
    panjang = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    return {"sampel_clip": n, "porsi_clip_ppm": round(n / len(y) * 1e6, 1), "kejadian_clip": int((panjang >= 2).sum())}


def audio_stats(y: np.ndarray, sr: int = SR) -> dict:
    return {"lufs": round(loudness_lufs(y, sr), 2), "rms_dbfs": round(dbfs(y), 2),
            "peak_dbfs": round(float(20 * np.log10(max(float(np.abs(y).max()), 1e-10))), 2),
            "porsi_hening": round(silence_ratio(y), 3), **clipping_stats(y)}


def _baca_cache(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def raw_stats(src: Path, cache_dir: Path) -> dict:
    """Statistik audio mentah (sebelum preprocessing), dengan cache JSON."""
    cache = cache_dir / f"{src.stem}.json"
    if (st := _baca_cache(cache)) is None:
        y, _ = sf.read(str(src), dtype="float32")
        st = {"id_rapat": src.stem, "varian": "mentah", **audio_stats(y)}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(st), encoding="utf-8")
    return st


def preprocess_variant(src: Path, dst: Path, varian: str) -> dict:
    """Buat varian a/b/c/d dari WAV raw dan simpan WAV PCM 16-bit 16 kHz mono ke dst.

    Urutan: filter ffmpeg (b/c/d) -> noisereduce (d) -> gain linear ke -23 LUFS -> limiter puncak -2 dBFS.
    Cache: kalau dst & statistiknya (dst.json) sudah ada, tidak diproses ulang.
    """
    cache = dst.with_suffix(".json")
    if dst.exists() and (st := _baca_cache(cache)) is not None:
        return st
    t0 = time.perf_counter()
    y = decode_ffmpeg(src, FILTER_VARIAN[varian])
    if varian == "d":
        import noisereduce as nr
        y = nr.reduce_noise(y=y, sr=SR, stationary=True, prop_decrease=NR_PROP_DECREASE).astype(np.float32)
    lufs_pra = loudness_lufs(y)
    gain_db = TARGET_LUFS - lufs_pra
    y, porsi_limit = peak_limiter(y * np.float32(10 ** (gain_db / 20)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    sementara = dst.with_suffix(".tmp.wav")
    sf.write(str(sementara), y, SR, subtype="PCM_16")
    sementara.replace(dst)
    st = {"id_rapat": src.stem, "varian": varian, **audio_stats(y), "gain_db": round(gain_db, 2),
          "porsi_dilimit": round(porsi_limit, 5), "waktu_detik": round(time.perf_counter() - t0, 1)}
    cache.write_text(json.dumps(st), encoding="utf-8")
    return st


def slice_clip(src: Path, dst: Path, mulai: float, selesai: float) -> Path:
    """Ambil klip [mulai, selesai] detik dari file (tanpa olahan tambahan). Cache."""
    if not dst.exists():
        info = sf.info(str(src))
        y, sr = sf.read(str(src), start=int(mulai * info.samplerate), stop=int(selesai * info.samplerate),
                        dtype="float32")
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), y, sr, subtype="PCM_16")
    return dst


# ---------------------------------------------------------------- bagian padat bicara (untuk referensi WER)
def speech_segments(path: Path) -> list[tuple[float, float]]:
    """Segmen ucapan (detik) menurut VAD Silero (faster-whisper)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    y, sr = sf.read(str(path), dtype="float32")
    if sr != SR:
        y, _ = load_audio(path)
    ts = get_speech_timestamps(y, VadOptions(min_silence_duration_ms=500, speech_pad_ms=100), sampling_rate=SR)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def densest_window(segments: list[tuple[float, float]], total: float, target: float = 90.0,
                   min_len: float = 60.0, max_len: float = 120.0, margin: float = 60.0) -> dict:
    """Rentang ±target detik yang paling padat ucapan. Batas rentang jatuh di jeda (awal/akhir segmen VAD),
    jadi tidak memotong kata. margin = jarak minimal dari awal/akhir file."""
    terbaik = None
    for a, _ in segments:
        if a < margin or a + min_len > total - margin:
            continue
        akhir = [e for _, e in segments if a + min_len <= e <= min(a + max_len, total - margin)]
        if not akhir:
            continue
        e = min(akhir, key=lambda x: abs(x - a - target))
        bicara = sum(max(0.0, min(e2, e) - max(a2, a)) for a2, e2 in segments)
        skor = bicara / (e - a)
        if terbaik is None or skor > terbaik["porsi_bicara"] + 1e-9:
            terbaik = {"mulai": round(a, 2), "selesai": round(e, 2), "porsi_bicara": round(skor, 3)}
    if terbaik is None:                              # tidak ada kandidat (file pendek / tanpa ucapan)
        a = max(0.0, min(margin, total - target))
        terbaik = {"mulai": round(a, 2), "selesai": round(min(total, a + target), 2), "porsi_bicara": float("nan")}
    return terbaik
