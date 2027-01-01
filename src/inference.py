"""Pipeline inferensi untuk tahap M3 (API): path audio -> transkrip -> teks bersih -> kategori -> kata kunci -> ringkasan.

Konfigurasi & model dibaca dari folder models/ yang ditulis notebook (Bagian K):
  models/pipeline_config.json   pengaturan (model Whisper, embedding, parameter segmentasi, dll.)
  models/classifier.joblib      model klasifikasi terbaik (opsional; tanpa ini kategori = None)
  models/topic_model.joblib     model topik aplikasi NMF (opsional; tanpa ini topik_dominan = [])

Contoh:
  from src.inference import NotulenPipeline
  hasil = NotulenPipeline("models").run("rapat_baru.wav", id_rapat="R99", meta={"judul": "..."})

Kemajuan proses: run(..., progres=fungsi) memanggil fungsi(tahap, persen) di setiap tahap (lihat TAHAP).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf

from src import anonymize as an
from src import audio_prep, features, preprocess, quality, stopword_topik, stt, summarize, topics
from src.export_mongo import meeting_doc, segment_doc

# tahap proses dan rentang progres (persen) perkiraan; "simpan" (97–100) dikerjakan pemanggil (API)
TAHAP = {"praproses_audio": (0, 5), "transkripsi": (5, 75), "preprocessing": (75, 80), "klasifikasi": (80, 84),
         "topik": (84, 87), "ringkasan": (87, 97), "simpan": (97, 100)}

# Metode ringkasan aplikasi. Bawaannya TextRank-TFIDF: ROUGE tertinggi pada ringkasan acuan (Bagian J) dan tidak
# perlu memuat model embedding. textrank_embedding dan lead_n tetap bisa dipilih lewat summary_method.
METODE_RINGKASAN = ("textrank_tfidf", "textrank_embedding", "lead_n")
METODE_RINGKASAN_BAWAAN = "textrank_tfidf"


def pilih_metode_ringkasan(cfg: dict) -> str:
    """summary_method dari konfigurasi; kosong = METODE_RINGKASAN_BAWAAN. Nilai tak dikenal -> ValueError."""
    metode = cfg.get("summary_method") or METODE_RINGKASAN_BAWAAN
    if metode not in METODE_RINGKASAN:
        raise ValueError(f"summary_method '{metode}' tidak dikenal; pilih salah satu dari {METODE_RINGKASAN}")
    return metode


class NotulenPipeline:
    def __init__(self, models_dir: str | Path = "models", root: str | Path | None = None,
                 whisper_model: str | None = None, summary_method: str | None = None):
        """whisper_model: ganti model Whisper untuk pemakaian ini saja; None = whisper_model di pipeline_config.json.
        summary_method: begitu juga untuk metode ringkasan (lihat METODE_RINGKASAN).

        Bawaannya small: lebih cepat di CPU dan WER-nya sudah diuji (Bagian D.2). Model yang mentranskripsi data latih
        (whisper_model_dataset, large-v3) hanya dicatat di konfigurasi dan tidak dipakai di sini."""
        self.models_dir = Path(models_dir)
        self.cfg = json.loads((self.models_dir / "pipeline_config.json").read_text(encoding="utf-8"))
        if whisper_model:
            self.cfg["whisper_model"] = whisper_model
        if summary_method:
            self.cfg["summary_method"] = summary_method
        self.cfg["summary_method"] = pilih_metode_ringkasan(self.cfg)
        self.root = Path(root) if root else self.models_dir.parent
        clf_path = self.models_dir / self.cfg.get("classifier_file", "classifier.joblib")
        self.clf = joblib.load(clf_path) if clf_path.exists() else None
        self.text_cfg = preprocess.TextConfig(**self.cfg.get("text_config", {}))
        self.names = an.load_name_list(self.root / self.cfg.get("daftar_nama", "data/reference/daftar_nama.txt"))
        topik_path = self.models_dir / (self.cfg.get("topic_file") or "topic_model.joblib")
        self.topik = joblib.load(topik_path) if topik_path.exists() else None
        self._whisper = None

    @property
    def whisper(self):
        if self._whisper is None:
            self._whisper = stt.load_whisper(self.cfg["whisper_model"])
        return self._whisper

    def panaskan(self) -> dict:
        """Muat dan jalankan sekali semua komponen berat (Whisper, classifier, model topik, YAKE, TextRank) pada
        data kecil buatan, supaya unggahan pertama tidak menanggung waktu muat model. Mengembalikan durasi per bagian
        (detik)."""
        import time
        waktu, t = {}, time.perf_counter()

        def catat(nama):
            nonlocal t
            sekarang = time.perf_counter()
            waktu[nama] = round(sekarang - t, 2)
            t = sekarang

        model = self.whisper
        catat("muat_whisper")
        # 2 detik nada rendah: cukup untuk menginisialisasi kernel CTranslate2 (hasil transkripsinya diabaikan)
        detik = np.arange(2 * 16000, dtype=np.float32) / 16000
        segs, _ = model.transcribe(0.05 * np.sin(2 * np.pi * 220 * detik).astype(np.float32), language="id",
                                   beam_size=1, vad_filter=False, condition_on_previous_text=False)
        list(segs)
        catat("whisper_uji")
        contoh = ["Pembahasan anggaran pendidikan untuk pembangunan gedung sekolah dasar di kabupaten tahun depan.",
                  "Dinas pekerjaan umum melaporkan perbaikan jalan provinsi yang rusak akibat banjir bulan lalu.",
                  "Rumah sakit daerah meminta tambahan tenaga kesehatan dan obat untuk puskesmas di desa terpencil."]
        bersih = [preprocess.clean_text(s, self.text_cfg) for s in contoh]
        if self.clf is not None and self.cfg.get("classifier_input") != "embedding":
            self.clf.predict(bersih)
        catat("klasifikasi")
        self.topik_segmen(contoh)
        catat("topik")
        features.keywords_yake(preprocess.clean_text(" ".join(contoh), preprocess.TextConfig(stemming=False)), k=5)
        summarize.textrank_tfidf(contoh, list(range(len(contoh))), 2)
        catat("kata_kunci_ringkasan")
        waktu["total"] = round(sum(waktu.values()), 2)
        return waktu

    def model_info(self) -> dict:
        return {"whisper": self.cfg["whisper_model"], "audio_varian": self.cfg.get("audio_varian", "b"),
                "klasifikasi": self.cfg.get("classifier_name"),
                "topik": self.topik["model"] if self.topik else None, "ringkasan": self.cfg.get("summary_method")}

    def topik_segmen(self, teks: list[str]) -> tuple[list[int | None], list[dict]]:
        """Topik dominan tiap segmen + 3 topik teratas rapat (rata-rata proporsi), dengan model NMF aplikasi."""
        if self.topik is None or not teks:
            return [None] * len(teks), []
        docs = [stopword_topik.teks_topik(t, self.text_cfg) for t in teks]
        D = topics.doc_topic_nmf(self.topik["nmf"].transform(self.topik["vectorizer"].transform(docs)))
        per_seg = [int(r.argmax()) if r.sum() > 0 else None for r in D]
        rata = D.mean(axis=0)
        dominan = [{"topik": int(t), "nama": self.topik["nama"][int(t)], "bobot": round(float(rata[t]), 4)}
                   for t in np.argsort(rata)[::-1][:3] if rata[t] > 0]
        return per_seg, dominan

    def run(self, audio_path: str | Path, id_rapat: str | None = None, meta: dict | None = None,
            work_dir: str | Path | None = None, progres=None) -> dict:
        def lapor(tahap: str, porsi: float = 0.0):
            if progres is not None:
                a, b = TAHAP[tahap]
                progres(tahap, int(a + (b - a) * porsi))

        audio_path = Path(audio_path)
        id_rapat = id_rapat or audio_path.stem
        meta = {"id_rapat": id_rapat, **(meta or {})}
        work = Path(work_dir or tempfile.mkdtemp(prefix="notulen_"))

        # 1) preprocessing audio: varian yang terpilih di notebook (Bagian C–D), tanpa trimming -> offset 0
        lapor("praproses_audio")
        varian = self.cfg.get("audio_varian", "b")
        wav = work / f"{id_rapat}_{varian}.wav"
        if varian == "mentah":
            if not wav.exists():
                sf.write(str(wav), audio_prep.decode_ffmpeg(Path(audio_path)), audio_prep.SR, subtype="PCM_16")
        else:
            audio_prep.preprocess_variant(Path(audio_path), wav, varian)
        offset = 0.0

        # 2) speech-to-text (cache JSON di work_dir)
        lapor("transkripsi")
        _ = self.whisper                                   # muat model dulu (dihitung bagian dari transkripsi)
        tr = stt.transcribe_file(self.whisper, wav, work / f"{id_rapat}.json", self.cfg["whisper_model"],
                                 offset=offset, id_rapat=id_rapat,
                                 vad_filter=self.cfg.get("whisper_vad_filter", True),
                                 beam_size=self.cfg.get("whisper_beam_size", 5),
                                 initial_prompt=self.cfg.get("initial_prompt"),
                                 pengaman=self.cfg.get("whisper_pengaman"),
                                 progres=lambda x: lapor("transkripsi", x))

        # 2b) buang loop halusinasi, cuplikan putar ulang, dan teks berulang panjang (sama dengan Bagian D.5)
        segs_bersih, _ = quality.bersihkan_segmen(tr["segments"],
                                                  quality.audio_berulang(audio_path, tr["durasi_audio_detik"]))
        tr = {**tr, "segments": segs_bersih}

        # 3) anonimisasi + segmentasi + teks bersih
        lapor("preprocessing")
        segs = [{**s, "text": an.anonymize(s["text"], self.names)[0]} for s in tr["segments"]]
        units = preprocess.merge_segments(segs, **self.cfg.get("segment_params", {}))
        bersih = [preprocess.clean_text(u["text"], self.text_cfg) for u in units]

        # 4) klasifikasi kategori per segmen
        lapor("klasifikasi")
        kategori, skor = [None] * len(units), [None] * len(units)
        if self.clf is not None and units:
            from src.classify import confidence
            X = (features.embed_texts([preprocess.light_clean(u["text"]) for u in units], work, self.cfg["embed_model"])
                 if self.cfg.get("classifier_input") == "embedding" else bersih)
            kategori = [str(k) for k in self.clf.predict(X)]
            skor = [float(v) for v in confidence(self.clf, X)]

        # 5) topik dominan per segmen dan per rapat (model topik aplikasi, Bagian H)
        lapor("topik")
        topik_seg, topik_dominan = self.topik_segmen([u["text"] for u in units])

        # 6) kata kunci (YAKE: tidak butuh korpus lain) + ringkasan TextRank
        lapor("ringkasan")
        teks_baca = preprocess.light_clean(" ".join(s["text"] for s in segs))
        tanpa_stem = preprocess.TextConfig(stemming=False)
        kata_kunci = features.keywords_yake(preprocess.clean_text(teks_baca, tanpa_stem), k=10)
        kalimat = preprocess.sentence_units(segs)
        n = self.cfg.get("summary_n", 8)
        kandidat = summarize.saring_kandidat([k["text"] for k in kalimat],
                                             buang_terpotong=self.cfg.get("summary_buang_terpotong", True))
        if self.cfg["summary_method"] == "lead_n":
            idx = summarize.lead_n(kandidat, n)
        elif self.cfg["summary_method"] == "textrank_embedding":
            emb = features.embed_texts([preprocess.summary_text(k["text"]) for k in kalimat], work, self.cfg["embed_model"], prefix="sent")
            idx = summarize.textrank_embedding(emb, kandidat, n)
        else:
            idx = summarize.textrank_tfidf([k["text"] for k in kalimat], kandidat, n)
        ringkasan = [kalimat[i] for i in idx]                                # kalimat asli (sudah dianonimkan)

        dist = {}
        for k in kategori:
            if k is not None:
                dist[k] = dist.get(k, 0) + 1
        meeting = meeting_doc(meta, tr["durasi_audio_detik"], " ".join(s["text"] for s in segs), ringkasan,
                              kata_kunci, topik_dominan, dist, self.model_info())
        segments = [segment_doc(f"{id_rapat}_{i:04d}", id_rapat, u["start"], u["end"], u["text"], b,
                                k, None if s is None else float(s), t)
                    for i, (u, b, k, s, t) in enumerate(zip(units, bersih, kategori, skor, topik_seg))]
        lapor("ringkasan", 1.0)
        return {"meeting": meeting, "segments": segments,
                "notulen_md": summarize.format_notulen(meta, [d["nama"] for d in topik_dominan], kata_kunci, ringkasan)}
