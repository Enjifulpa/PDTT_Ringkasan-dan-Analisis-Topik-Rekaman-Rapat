"""Draf transkrip referensi untuk post-editing manual (Bagian D).

Draf dibuat dengan model Whisper yang BERBEDA dari yang dievaluasi (base/small), lalu dikoreksi manusia sambil
mendengarkan klip. Hasil koreksi disalin ke data/reference/transkrip_<id>.txt dan menjadi referensi WER.

  python src/draf_referensi.py                      # semua klip referensi, large-v3 (medium kalau terlalu lambat)
  python src/draf_referensi.py --only R05 R17

Keluaran:
  data/reference/draf/draf_<id>.txt                 draf untuk diedit, satu segmen per baris "[mm:ss] teks".
                                                    File yang sudah ada TIDAK ditimpa (bisa berisi hasil edit).
  data/transcripts/draf_referensi/<model>/<id>.json draf mentah, jangan diedit: dipakai D.2 untuk menghitung seberapa
                                                    banyak koreksi manualnya.
  data/transcripts/draf_referensi/info.json         model yang dipakai, waktu proses, dan alasan pemilihannya.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402

from src import stt  # noqa: E402

REFERENSI = ["R05", "R07", "R10", "R17"]
MODEL_UTAMA, MODEL_CADANGAN = "large-v3", "medium"
BATAS_MENIT = 20                               # batas waktu proses semua klip dengan MODEL_UTAMA
OPSI = {"condition_on_previous_text": False}   # opsi lain memakai bawaan faster-whisper

KEPALA = """# DRAF transkrip {id_rapat} (Whisper {model}), BELUM dikoreksi. Ini bukan file referensi.
# Klip: data/interim/referensi_dengar/transkrip_{id_rapat}.wav  ([mm:ss] = posisi di klip ini)
# Koreksi sambil mendengarkan: tulis SEMUA kata yang diucapkan apa adanya, termasuk "eh", pengulangan, dan nama orang.
# Kata bahasa Bali ditulis sesuai yang terdengar. Yang benar-benar tidak bisa dipastikan: tulis [tidak jelas].
# Cek juga ucapan yang TIDAK ada di draf: bagian yang dilewati model tidak akan terlihat di sini.
# Kalau selesai, salin teksnya ke data/reference/transkrip_{id_rapat}.txt di bawah baris # (tanpa timestamp).
"""


def mmss(detik: float) -> str:
    return f"{int(detik) // 60:02d}:{int(detik) % 60:02d}"


def tulis_draf(path: Path, tr: dict) -> bool:
    """Tulis draf untuk diedit. File yang sudah ada tidak ditimpa. Return True kalau ditulis."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    baris = [f"[{mmss(s['start'])}] {s['text']}" for s in tr["segments"] if s["text"].strip()]
    path.write_text(KEPALA.format(id_rapat=tr["id_rapat"], model=tr["model"]) + "\n" + "\n".join(baris) + "\n",
                    encoding="utf-8")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=REFERENSI)
    ap.add_argument("--model", default=MODEL_UTAMA)
    a = ap.parse_args()
    klip = {i: ROOT / "data/interim/referensi_dengar" / f"transkrip_{i}.wav" for i in a.only}
    hilang = [i for i, p in klip.items() if not p.exists()]
    if hilang:
        sys.exit(f"Klip belum ada untuk {hilang}: jalankan notebook sampai D.1.")
    durasi = {i: sf.info(str(p)).duration for i, p in klip.items()}
    urut = sorted(klip, key=durasi.get)                    # klip terpendek dulu, untuk mengukur kecepatan
    dasar = ROOT / "data/transcripts/draf_referensi"

    def proses(nama_model: str, batas: float | None) -> tuple[dict, float | None]:
        t0 = time.perf_counter()
        model = stt.load_whisper(nama_model, compute_type="int8")
        print(f"{nama_model} dimuat ({time.perf_counter() - t0:.0f} dtk, termasuk unduhan bila perlu)", flush=True)
        hasil = {}
        for n, i in enumerate(urut):
            tr = stt.transcribe_file(model, klip[i], dasar / nama_model / f"{i}.json", nama_model, id_rapat=i,
                                     language="id", vad_filter=True, pengaman=OPSI)
            hasil[i] = tr
            print(f"  {i}: {tr['waktu_proses_detik']:.0f} dtk (RTF {tr['rtf']:.2f}), {len(tr['segments'])} segmen",
                  flush=True)
            if n == 0 and batas:
                kira = tr["rtf"] * sum(durasi.values()) / 60
                print(f"  perkiraan semua klip: {kira:.1f} menit (batas {batas} menit)", flush=True)
                if kira > batas:
                    return hasil, kira
        return hasil, None

    model_dipakai, alasan = a.model, f"{a.model} selesai dalam batas {BATAS_MENIT} menit"
    hasil, lambat = proses(a.model, BATAS_MENIT if a.model == MODEL_UTAMA else None)
    if lambat:
        model_dipakai = MODEL_CADANGAN
        alasan = (f"{a.model} terlalu lambat di CPU: perkiraan {lambat:.0f} menit untuk semua klip "
                  f"(batas {BATAS_MENIT} menit), diukur dari {urut[0]}")
        hasil, _ = proses(MODEL_CADANGAN, None)
    for i, tr in hasil.items():
        p = ROOT / "data/reference/draf" / f"draf_{i}.txt"
        print(f"{p.relative_to(ROOT)}: {'ditulis' if tulis_draf(p, tr) else 'SUDAH ADA, tidak ditimpa'}")
    info = {"metode_referensi": f"post-editing manual atas draf Whisper {model_dipakai}",
            "model_draf": model_dipakai, "model_dievaluasi": ["base", "small"], "alasan": alasan, "compute_type": "int8", "language": "id", "vad_filter": True,
            **OPSI, "waktu_proses_menit": round(sum(t["waktu_proses_detik"] for t in hasil.values()) / 60, 1),
            "klip": sorted(hasil), "dibuat": datetime.now().isoformat(timespec="seconds")}
    (dasar / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
