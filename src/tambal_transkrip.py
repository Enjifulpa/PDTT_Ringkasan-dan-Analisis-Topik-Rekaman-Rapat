"""Perbaikan transkrip dataset (Bagian D.5): bagian yang gagal ditranskripsi diulang, bagian yang tidak dipakai dibuang.

Whisper kadang gagal pada satu jendela 30 detik: ucapannya hilang atau hanya ditulis "Terima kasih". Bagian itu
ditranskripsi ulang dengan vad_filter=False, kalau perlu dengan jendela yang digeser. Transkrip asli
(data/transcripts/large-v3_aman/) TIDAK diubah; perbaikan diterapkan notebook saat memuat transkrip.

  python src/tambal_transkrip.py     # transkripsi ulang (cache) + isi kolom perbaikan_transkrip di metadata.csv

Hasil: data/transcripts/tambalan/<id>.json (memuat teks, tidak di-commit).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import stt  # noqa: E402
from src.utils import format_waktu  # noqa: E402

MODEL, VARIAN = "large-v3", "b"
LOGPROB_MIN = -0.7      # segmen tambalan di bawah ini dibuang (mis. "Terima kasih." karangan di ujung klip)

# (mulai, selesai) = bagian transkrip yang diganti, detik dalam rekaman; jendela = audio yang ditranskripsi ulang
# (satu atau beberapa potong; hasil Whisper di bagian ini sangat peka terhadap batas jendela).
# aksi "sisip"/"dipulihkan": teks lama diganti teks baru (dipulihkan = semula dibuang karena dikira noise).
# aksi "buang": teks lama dihapus; teks baru disimpan tetapi tidak dipakai. aksi dan catatan bisa diubah tanpa transkripsi ulang.
# Tiap bagian sudah dibandingkan dengan hasil dari audio mentah; hanya teks yang cocok di keduanya yang disisipkan.
DAFTAR = {
    "R05": [dict(mulai=a, selesai=b, aksi="sisip") for a, b in
            [(171.06, 212.76), (445.6, 482.16), (593.61, 603.72), (919.23, 932.77), (937.19, 946.8),
             (1097.69, 1107.6), (1112.08, 1120.14), (1169.15, 1187.05)]]
           + [dict(mulai=528.63, selesai=557.53, jendela=(528.63, 561.17), aksi="sisip")],
    "R11": [dict(mulai=918.19, selesai=950.02, aksi="dipulihkan",
                 catatan="semula dikira noise; ternyata ucapan yang gagal ditranskripsi")],
    "R16": [dict(mulai=1147.79, selesai=1179.56, jendela=[(1147.79, 1158.38), (1158.38, 1168.97), (1168.97, 1179.56)],
                 aksi="dipulihkan",
                 catatan="semula dikira noise; ternyata ucapan yang gagal ditranskripsi")],
    "R17": [dict(mulai=705.75, selesai=730.91, jendela=(722.52, 730.91), aksi="sisip",
                 catatan="hanya 8 detik terakhir yang pulih; sisanya tidak pasti, dibiarkan kosong")],
    "R19": [dict(mulai=1095.35, selesai=1120.25, jendela=(1111.95, 1120.25), aksi="sisip",
                 catatan="hanya 8 detik terakhir yang pulih, maknanya kurang jelas; sisanya dibiarkan kosong")],
}


def path_tambalan(id_rapat: str, root: Path = ROOT) -> Path:
    return Path(root) / "data/transcripts/tambalan" / f"{id_rapat}.json"


def n_kata(segmen: list[dict]) -> int:
    return sum(len(s["text"].split()) for s in segmen)


def terapkan(tr: dict, id_rapat: str, root: Path = ROOT) -> tuple[dict, list[dict]]:
    """Terapkan perbaikan ke satu transkrip. Return (transkrip baru, ringkasan tiap bagian tanpa teks).

    Segmen lama yang seluruhnya di dalam bagian dihapus; yang melewati batasnya dipotong waktunya, teksnya tetap."""
    f = path_tambalan(id_rapat, root)
    if not f.exists():
        return tr, []
    segs, ringkas = list(tr["segments"]), []
    atur = {d["mulai"]: d for d in DAFTAR.get(id_rapat, [])}          # aksi & catatan selalu dari DAFTAR, bukan dari cache
    for t in json.loads(f.read_text(encoding="utf-8")):
        t = {**t, "aksi": atur[t["mulai"]]["aksi"], "catatan": atur[t["mulai"]].get("catatan", "")}
        a, b = t["mulai"], t["selesai"]
        sisa, lama = [], []
        for s in segs:
            if s["start"] >= a - 0.05 and s["end"] <= b + 0.05:
                lama.append(s)
            elif s["start"] < b and s["end"] > b and s["start"] >= a - 0.05:
                sisa.append({**s, "start": b})
            else:
                sisa.append(s)
        baru = t["segments"] if t["aksi"] != "buang" else []
        segs = sorted(sisa + baru, key=lambda s: s["start"])
        ringkas.append({"id_rapat": id_rapat, "mulai": format_waktu(a), "selesai": format_waktu(b), "aksi": t["aksi"],
                        "kata_lama": n_kata(lama), "kata_baru": n_kata(baru), "kata_tersimpan": n_kata(t["segments"]),
                        "catatan": t.get("catatan", "")})
    segs = [{**s, "id": i} for i, s in enumerate(segs)]
    return {**tr, "segments": segs, "text": " ".join(s["text"] for s in segs)}, ringkas


def teks_metadata(ringkas: list[dict]) -> str:
    return "; ".join(f"{r['aksi']} {r['mulai']}-{r['selesai']} ({r['kata_lama']}->{r['kata_baru']} kata)"
                     + (f" [{r['catatan'].replace(';', ',')}]" if r["catatan"] else "") for r in ringkas)


def main() -> None:
    import soundfile as sf

    from src.download_audio import muat_metadata

    model = None
    meta_path = ROOT / "data/raw/metadata.csv"
    meta = muat_metadata(meta_path)
    for i, daftar in DAFTAR.items():
        f = path_tambalan(i)
        if not f.exists():
            model = model or stt.load_whisper(MODEL)
            hasil = []
            for t in sorted(daftar, key=lambda t: t["mulai"]):
                jendela = t.get("jendela", (t["mulai"], t["selesai"]))
                segs = []
                for a, b in (jendela if isinstance(jendela, list) else [jendela]):
                    y, _ = sf.read(str(ROOT / f"data/interim/audio_prep/{VARIAN}/{i}.wav"), start=int(a * 16000),
                                   stop=int(b * 16000), dtype="float32")
                    gen, _ = model.transcribe(y, language="id", beam_size=5, vad_filter=False, **stt.PENGAMAN_HALUSINASI)
                    segs += [{"start": round(max(t["mulai"], a + s.start), 2), "end": round(min(t["selesai"], a + s.end), 2),
                              "text": s.text.strip(), "avg_logprob": round(s.avg_logprob, 3),
                              "no_speech_prob": round(s.no_speech_prob, 3), "compression_ratio": round(s.compression_ratio, 2),
                              "temperature": s.temperature, "tambalan": True} for s in gen
                             if s.avg_logprob >= LOGPROB_MIN and t["mulai"] - 0.3 <= a + s.start < t["selesai"]]
                hasil.append({**t, "jendela": jendela, "model": MODEL, "varian": VARIAN, "vad_filter": False,
                              "segments": segs})
                print(f"{i} {format_waktu(t['mulai'])}-{format_waktu(t['selesai'])} {t['aksi']}: {n_kata(segs)} kata", flush=True)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
        asli = json.loads((ROOT / f"data/transcripts/{MODEL}_aman/{i}_{VARIAN}.json").read_text(encoding="utf-8"))
        _, ringkas = terapkan(asli, i)
        meta.loc[meta["id_rapat"] == i, "perbaikan_transkrip"] = teks_metadata(ringkas)
    meta.sort_values("id_rapat").to_csv(meta_path, index=False, encoding="utf-8-sig")
    print("Kolom perbaikan_transkrip di metadata.csv diperbarui.")


if __name__ == "__main__":
    main()
