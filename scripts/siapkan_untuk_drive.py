"""Susun outputs/untuk_drive/PDTT_Kasus7/: bahan Google Drive untuk menjalankan notebook di Colab tanpa audio.

Isi: src/, notebook (tanpa output), transkrip teranonim & dataset segmen, label, model, tabel & gambar
hasil Bagian B–E dan ROUGE (J.2) yang ditampilkan ulang di Colab, tidak dihitung ulang.
Tidak ikut: audio, transkrip Whisper mentah, apa pun di data/reference/ (ringkasan acuan, transkrip referensi WER,
daftar/kandidat nama, draf), dan .env.
Setelah disusun, seluruh folder dipindai dari nama di data/reference/daftar_nama.txt.

    python scripts/siapkan_untuk_drive.py                # susun + pindai
    python scripts/siapkan_untuk_drive.py --pindai DIR   # hanya pindai folder lain
"""
import json, re, shutil, sys
from pathlib import Path
import nbformat

sys.dont_write_bytecode = True   # memuat model mengimpor src/ dari folder yang dipindai: jangan tinggalkan __pycache__

R = Path(__file__).resolve().parents[1]
TUJ = R / "outputs/untuk_drive/PDTT_Kasus7"
NB = "notebooks/PDTT_Kasus7_Notulen_Rapat.ipynb"
TABEL = ["B_inventaris_audio", "C_evaluasi_preprocessing_audio", "C_clipping_per_sumber", "D_rentang_referensi_wer",
         "D_perbandingan_whisper_varian", "D_wer_per_sumber_rekaman", "D_wer_per_klip", "D_keputusan_varian",
         "D_koreksi_manual_draf", "D_cek_model_dataset", "D_contoh_kesalahan_small_b",
         "D_perkiraan_durasi_transkripsi", "D_transkripsi_penuh_large-v3", "D_perbaikan_transkrip",
         "D_cek_mutu_transkrip", "D_cek_mutu_rincian", "E_statistik_anonimisasi", "J_rouge_rata2", "J_rouge_per_rapat"]
GAMBAR = ["B_durasi_rekaman", "C_waveform_spektrogram_feed_langsung_R07", "C_waveform_spektrogram_mic_kamera_R05",
          "C_waveform_spektrogram_zoom_R10", "D_wer_per_sumber_rekaman", "J_rouge"]
# berkas yang tidak boleh ikut: seluruh data/reference/, juga nama-nama berikut di folder mana pun;
# "draf" hanya dicek di data/ (src/draf_referensi.py adalah kode biasa)
DILARANG = re.compile(r"(?i)(^data/reference/.+|daftar_nama|kandidat_nama|(^|/)transkrip_[^/]*\.txt$|^data/.*draf|^data/transcripts/.+"
                      r"|^data/interim/.+|\.(wav|mp3|m4a|mp4|webm|ogg|flac|opus)$|(^|/)\.env$)")


def nama_daftar() -> list[str]:
    f = R / "data/reference/daftar_nama.txt"
    if not f.exists():
        raise SystemExit("data/reference/daftar_nama.txt tidak ada: pemindaian nama tidak bisa dilakukan.")
    t = f.read_text(encoding="utf-8-sig")
    return sorted({b.strip() for b in t.splitlines() if b.strip() and not b.startswith("#") and len(b.strip()) > 2})


def string_dalam(f: Path):
    """Semua string di berkas .npy/.joblib (kosakata TF-IDF, nama kelas, dsb.), termasuk array numpy bertipe teks."""
    import joblib
    import numpy as np
    if str(f.parents[1]) not in sys.path:        # model memakai kelas dari src/ (folder yang dipindai)
        sys.path.insert(0, str(f.parents[1]))
    obj = np.load(f, allow_pickle=False) if f.suffix == ".npy" else joblib.load(f)   # hanya berkas buatan sendiri
    tumpukan, dilihat = [obj], set()
    while tumpukan:
        o = tumpukan.pop()
        if isinstance(o, (str, bytes)):
            yield o if isinstance(o, str) else o.decode("utf-8", errors="ignore")
        elif id(o) in dilihat:
            continue
        elif isinstance(o, np.ndarray):
            dilihat.add(id(o))
            if o.dtype.kind in "USO":
                tumpukan.extend(o.ravel().tolist())
        elif isinstance(o, dict):
            dilihat.add(id(o))
            tumpukan.extend([*o.keys(), *o.values()])
        elif isinstance(o, (list, tuple, set, frozenset)):
            dilihat.add(id(o))
            tumpukan.extend(o)
        elif hasattr(o, "__dict__"):
            dilihat.add(id(o))
            tumpukan.append(vars(o))


def pindai(folder: Path) -> dict:
    nama = nama_daftar()
    pola = re.compile(r"(?i)\b(" + "|".join(re.escape(n) for n in sorted(nama, key=len, reverse=True)) + r")\b")
    temuan, terlarang = {}, []
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        rel = f.relative_to(folder).as_posix()
        if DILARANG.search(rel):
            terlarang.append(rel)
        b = f.read_bytes()
        if f.suffix == ".ipynb":   # gambar base64 dibuang dulu supaya tidak ada kecocokan palsu
            nb = json.loads(b)
            for c in nb["cells"]:
                for o in c.get("outputs", []):
                    o.get("data", {}).pop("image/png", None)
            b = json.dumps(nb, ensure_ascii=False).encode("utf-8")
        if f.suffix == ".png":
            continue
        t = b.decode("utf-8", errors="ignore")
        h = sorted({m.group(1).lower() for m in pola.finditer(t)})
        if f.suffix in (".joblib", ".npy"):   # biner: muat, lalu periksa tiap string di dalamnya satu per satu
            h = sorted(set(h) | {m.group(1).lower() for v in string_dalam(f) for m in pola.finditer(v)})
        if h:
            temuan[rel] = h
    return {"jumlah_nama_di_daftar": len(nama), "temuan": temuan, "berkas_terlarang": terlarang}


def salin(rel: str):
    s, d = R / rel, TUJ / rel
    d.parent.mkdir(parents=True, exist_ok=True)
    if s.is_dir():
        shutil.copytree(s, d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    else:
        shutil.copy2(s, d)


def susun():
    if TUJ.exists():
        shutil.rmtree(TUJ)
    for rel in ["src", "requirements.txt", "data/raw/sources.csv", "data/raw/metadata.csv", "data/processed",
                "data/labels/label_segmen.csv", "models",
                *[f"outputs/tables/{t}.csv" for t in TABEL], *[f"outputs/figures/{g}.png" for g in GAMBAR]]:
        salin(rel)
    nb = nbformat.read(R / NB, 4)          # notebook tanpa output (output dibuat ulang di Colab)
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
        c.metadata.pop("execution", None)
    (TUJ / "notebooks").mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, TUJ / NB)
    for sub in ["data/raw/audio", "data/interim", "data/transcripts", "outputs/logs"]:
        (TUJ / sub).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    if "--pindai" not in sys.argv:
        susun()
    folder = Path(sys.argv[sys.argv.index("--pindai") + 1]) if "--pindai" in sys.argv else TUJ
    hasil = pindai(folder)
    ukuran = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    print(json.dumps({**hasil, "berkas": sum(1 for p in folder.rglob('*') if p.is_file()),
                      "ukuran_MB": round(ukuran / 2**20, 2)}, indent=1, ensure_ascii=False))
