"""Bagian D: speech-to-text dengan faster-whisper + evaluasi WER/CER (jiwer)."""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import jiwer

from src.utils import parse_waktu


# ---------------------------------------------------------------- transkripsi
# Pengaman halusinasi. Tiga ambang terakhir sudah aktif secara bawaan di faster-whisper (2.4 / -1.0 / 0.6);
# compression_ratio diturunkan ke 2.15 karena loop yang lolos di transkrip lama rasionya 2,18-2,35.
PENGAMAN_HALUSINASI = {
    "condition_on_previous_text": False,   # teks jendela sebelumnya tidak jadi prompt -> loop tidak menular
    "compression_ratio_threshold": 2.15,   # teks terlalu berulang -> ulangi decoding dengan temperatur lebih tinggi
    "log_prob_threshold": -1.0,            # keyakinan terlalu rendah -> ulangi decoding
    "no_speech_threshold": 0.6,            # peluang "tanpa ucapan" > ini DAN keyakinan rendah -> jendela dilewati
}


def load_whisper(size: str, device: str = "cpu", compute_type: str = "int8", cpu_threads: int = 0):
    """Muat model Whisper. Di CPU, compute_type int8 = paling cepat dengan penurunan akurasi kecil."""
    from faster_whisper import WhisperModel
    return WhisperModel(size, device=device, compute_type=compute_type, cpu_threads=cpu_threads)


def load_audio_16k(audio_path: Path):
    """Audio -> float32 16 kHz mono untuk Whisper. Didekode sendiri (soundfile, atau ffmpeg untuk format lain)
    karena decode_audio bawaan faster-whisper 1.2.1 memanggil PyAV dengan argumen yang sudah dihapus di PyAV 19."""
    import numpy as np
    import soundfile as sf
    try:
        y, sr = sf.read(str(audio_path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr == 16000:
            return np.ascontiguousarray(y, dtype=np.float32)
    except Exception:
        pass
    from src.audio_prep import decode_ffmpeg
    return decode_ffmpeg(Path(audio_path))


def transcribe_file(model, audio_path: Path, out_json: Path, model_name: str, language: str = "id",
                    beam_size: int = 5, vad_filter: bool = True, initial_prompt: str | None = None,
                    offset: float = 0.0, id_rapat: str | None = None, pengaman: dict | None = None,
                    progres=None) -> dict:
    """Transkripsi satu file dan simpan JSON (segmen bertimestamp). Kalau JSON sudah ada -> muat saja (cache).

    vad_filter=True: Silero VAD membuang bagian tanpa ucapan (hening, musik, jeda) SEBELUM masuk Whisper,
    sehingga Whisper tidak "berhalusinasi" menulis teks pada bagian itu. Timestamp tetap mengikuti audio asli.

    offset: ditambahkan ke start/end segmen (hening awal yang dibuang saat preprocessing),
            supaya timestamp cocok dengan posisi di data/raw/audio/.

    pengaman: ambang anti-halusinasi (mis. PENGAMAN_HALUSINASI); None = bawaan faster-whisper.
              Dicatat di JSON. Simpan hasil dengan/tanpa pengaman di folder berbeda karena cache hanya melihat path.

    progres: fungsi opsional progres(porsi) dengan porsi 0–1 (posisi segmen terakhir / durasi audio), dipakai API
             untuk menampilkan kemajuan transkripsi.
    """
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    segments, info = model.transcribe(load_audio_16k(audio_path), language=language, beam_size=beam_size,
                                      vad_filter=vad_filter, initial_prompt=initial_prompt, **(pengaman or {}))
    segs = []
    for i, s in enumerate(segments):          # generator: transkripsi sebenarnya berjalan di sini
        segs.append({"id": i, "start": round(s.start + offset, 2), "end": round(s.end + offset, 2),
                     "text": s.text.strip(), "avg_logprob": round(s.avg_logprob, 3),
                     "no_speech_prob": round(s.no_speech_prob, 3),
                     "compression_ratio": round(s.compression_ratio, 2), "temperature": s.temperature})
        if progres is not None and info.duration:
            progres(min(1.0, s.end / info.duration))
    detik = time.perf_counter() - t0
    hasil = {
        "id_rapat": id_rapat or audio_path.stem,
        "model": model_name,
        "language": language,
        "vad_filter": vad_filter,
        "beam_size": beam_size,
        "pengaman": pengaman,
        "durasi_audio_detik": round(info.duration, 2),
        "offset_awal_detik": offset,
        "waktu_proses_detik": round(detik, 2),
        "rtf": round(detik / max(info.duration, 1e-6), 3),   # real-time factor: <1 = lebih cepat dari durasi audio
        "dibuat": datetime.now().isoformat(timespec="seconds"),
        "segments": segs,
        "text": " ".join(s["text"] for s in segs),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
    return hasil


def estimate_full_time(model, audio_path: Path, clip_path: Path, out_json: Path, model_name: str,
                       total_audio_detik: float, clip_sec: float = 180, **transcribe_kwargs) -> dict:
    """Perkirakan lama transkripsi penuh dari SATU klip uji.

    Klip clip_sec detik diambil dari TENGAH audio_path (bagian tengah rapat biasanya padat ucapan,
    jadi perkiraannya cenderung aman / tidak terlalu optimis). RTF klip x total durasi = perkiraan.
    """
    import soundfile as sf
    info = sf.info(str(audio_path))
    if not clip_path.exists():
        mulai = max(0.0, info.duration / 2 - clip_sec / 2)
        y, sr = sf.read(str(audio_path), start=int(mulai * info.samplerate),
                        stop=int(min(info.duration, mulai + clip_sec) * info.samplerate))
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(clip_path), y, sr, subtype="PCM_16")
    tr = transcribe_file(model, clip_path, out_json, model_name, **transcribe_kwargs)
    rtf = tr["rtf"]
    return {"model": model_name, "klip_uji": audio_path.stem, "durasi_klip_detik": tr["durasi_audio_detik"],
            "waktu_klip_detik": tr["waktu_proses_detik"], "rtf": rtf,
            "total_audio_menit": round(total_audio_detik / 60, 1),
            "perkiraan_menit": round(rtf * total_audio_detik / 60, 1)}


# ---------------------------------------------------------------- transkrip referensi
TEMPLATE_REFERENSI = """# Transkrip manual untuk evaluasi WER — rekaman {id_rapat}
# Dengarkan file data/raw/audio/{id_rapat}.wav pada rentang di bawah (posisi di dalam file potongan 20 menit).
{info}# mulai: {mulai}
# selesai: {selesai}
# Petunjuk: tulis SEMUA kata yang diucapkan apa adanya, termasuk "eh", pengulangan, dan nama orang.
# Kata bahasa Bali ditulis sesuai yang terdengar. Yang benar-benar tidak bisa dipastikan: tulis [tidak jelas].
# Angka tulis sebagai angka (2025, 15 miliar). Tanda baca dan huruf besar tidak berpengaruh.
# Kalau rentangnya diubah, ubah juga baris mulai/selesai di atas. Baris yang diawali # diabaikan.
# Tulis transkrip di bawah baris ini.
"""


def make_reference_template(path: Path, id_rapat: str, mulai: str = "00:02:00", selesai: str = "00:04:00",
                            info: list[str] | None = None) -> bool:
    """Buat file template kosong kalau belum ada (isian lama tidak pernah ditimpa). Return True kalau dibuat.
    info = baris keterangan tambahan (posisi di video asli, sumber rekaman, dll.)."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    teks_info = "".join(f"# {b}\n" for b in (info or []))
    path.write_text(TEMPLATE_REFERENSI.format(id_rapat=id_rapat, mulai=mulai, selesai=selesai, info=teks_info),
                    encoding="utf-8")
    return True


def read_reference(path: Path) -> dict | None:
    """Baca transkrip_<id>.txt. Return None kalau teksnya masih kosong (belum diisi)."""
    mulai = selesai = None
    baris_teks = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        m = re.match(r"#\s*(mulai|selesai)\s*:\s*(\S+)", s, flags=re.I)
        if m:
            nilai = parse_waktu(m.group(2))
            if m.group(1).lower() == "mulai":
                mulai = nilai
            else:
                selesai = nilai
        elif s and not s.startswith("#"):
            baris_teks.append(re.sub(r"^\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", s))   # sisa timestamp draf, kalau ada
    teks = " ".join(baris_teks).strip()
    if not teks or mulai is None or selesai is None:
        return None
    return {"id_rapat": path.stem.replace("transkrip_", ""), "mulai": mulai, "selesai": selesai, "text": teks}


# ---------------------------------------------------------------- WER / CER
def normalize_for_wer(text: str) -> str:
    """Normalisasi yang SAMA untuk referensi & hipotesis: huruf kecil, buang tanda baca,
    pisahkan huruf-angka ('rp15' -> 'rp 15'), rapikan spasi."""
    t = text.lower()
    t = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# penanda ucapan yang tidak bisa dipastikan penyunting: [tidak jelas], (tidak jelas), [tdk jelas], [tidak jelas 00:12]
_TIDAK_JELAS = re.compile(r"[\[(]\s*(?:tidak|tdk|tak|kurang|ga?k)\s*(?:ter)?(?:jelas|dengar)[^\])]*[\])]", flags=re.I)
_TANDA = "\x00"


def buang_tidak_jelas(reference: str, hypothesis: str) -> tuple[str, str, int]:
    """Keluarkan bagian [tidak jelas] dari perhitungan WER, di KEDUA sisi.

    Kalau tandanya hanya dihapus dari referensi, kata yang ditulis Whisper untuk bagian itu terhitung sebagai sisipan
    yang salah, padahal tidak ada yang tahu ucapan sebenarnya. Di sini referensi dan hipotesis disejajarkan dengan jarak
    edit minimum, dan tanda itu boleh menyerap berapa pun kata hipotesis tanpa biaya. Kata yang terserap ikut dibuang.
    Return: (referensi ternormalisasi, hipotesis ternormalisasi, jumlah tanda)."""
    potong = _TIDAK_JELAS.split(reference)
    ref: list[str] = []
    for n, bagian in enumerate(potong):
        ref += ([_TANDA] if n else []) + normalize_for_wer(bagian).split()
    hyp = normalize_for_wer(hypothesis).split()
    n_tanda = len(potong) - 1
    if n_tanda:
        R, H = len(ref), len(hyp)
        d = [[0] * (H + 1) for _ in range(R + 1)]
        for j in range(1, H + 1):
            d[0][j] = j
        for i in range(1, R + 1):
            tanda = ref[i - 1] == _TANDA
            d[i][0] = d[i - 1][0] + (not tanda)
            for j in range(1, H + 1):
                d[i][j] = (min(d[i - 1][j], d[i][j - 1]) if tanda else
                           min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1))
        i, j, buang = R, H, set()
        while i > 0:                                        # telusuri balik, catat kata yang terserap tanda
            if ref[i - 1] == _TANDA:
                if d[i][j] == d[i - 1][j]:
                    i -= 1
                else:
                    j -= 1
                    buang.add(j)
            elif j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
                i, j = i - 1, j - 1
            elif d[i][j] == d[i - 1][j] + 1:
                i -= 1
            else:
                j -= 1
        ref = [w for w in ref if w != _TANDA]
        hyp = [w for k, w in enumerate(hyp) if k not in buang]
    return " ".join(ref), " ".join(hyp), n_tanda


def wer_cer(reference: str, hypothesis: str) -> dict:
    """WER/CER setelah normalisasi. Bagian bertanda [tidak jelas] tidak dihitung (lihat buang_tidak_jelas)."""
    ref, hyp, n_tanda = buang_tidak_jelas(reference, hypothesis)
    out = jiwer.process_words(ref, hyp)
    return {"wer": out.wer, "cer": jiwer.cer(ref, hyp), "substitusi": out.substitutions,
            "penghapusan": out.deletions, "penyisipan": out.insertions, "jumlah_kata_ref": len(ref.split()),
            "bagian_tidak_jelas": n_tanda}


def koreksi_draf(refs: list[dict], folder_draf: Path) -> list[dict]:
    """WER/CER draf mentah terhadap referensi hasil edit = seberapa banyak koreksi manualnya.

    BUKAN ukuran mutu model yang setara dengan base/small: referensinya berasal dari draf ini sendiri, sehingga
    angkanya cenderung terlalu rendah. refs = keluaran read_reference; klip tanpa draf dilewati."""
    baris = []
    for r in refs:
        f = folder_draf / f"{r['id_rapat']}.json"
        if not f.exists():
            continue
        tr = json.loads(f.read_text(encoding="utf-8"))
        h = wer_cer(r["text"], tr["text"])
        baris.append({"id_rapat": r["id_rapat"], "model_draf": tr["model"], "kata_draf": len(normalize_for_wer(tr["text"]).split()),
                      **h, "rentang_sama": abs(tr["durasi_audio_detik"] - (r["selesai"] - r["mulai"])) <= 2})
    return baris


def error_examples(reference: str, hypothesis: str) -> dict[str, Counter]:
    """Pasangan kata yang salah (substitusi), kata yang hilang, dan kata sisipan."""
    ref, hyp, _ = buang_tidak_jelas(reference, hypothesis)
    out = jiwer.process_words(ref, hyp)
    sub, ins, dele = jiwer.collect_error_counts(out)
    return {"substitusi": Counter(sub), "penyisipan": Counter(ins), "penghapusan": Counter(dele)}
