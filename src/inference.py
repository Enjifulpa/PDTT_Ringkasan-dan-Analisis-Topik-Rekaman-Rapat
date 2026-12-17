"""Pipeline inferensi untuk tahap M3 (API): path audio -> transkrip -> teks bersih -> kategori -> kata kunci -> ringkasan.

Konfigurasi & model dibaca dari folder models/ yang ditulis notebook (Bagian K):
  models/pipeline_config.json   pengaturan (model Whisper, embedding, parameter segmentasi, dll.)
  models/classifier.joblib      model klasifikasi terbaik (opsional; tanpa ini kategori = None)

Contoh:
  from src.inference import NotulenPipeline
  hasil = NotulenPipeline("models").run("rapat_baru.wav", id_rapat="R99", meta={"judul": "..."})
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import soundfile as sf

from src import anonymize as an
from src import audio_prep, features, preprocess, quality, stt, summarize
from src.export_mongo import meeting_doc, segment_doc


class NotulenPipeline:
    def __init__(self, models_dir: str | Path = "models", root: str | Path | None = None,
                 whisper_model: str | None = None):
        """whisper_model: ganti model Whisper untuk pemakaian ini saja; None = whisper_model di pipeline_config.json.

        Bawaannya small: lebih cepat di CPU dan WER-nya sudah diuji (Bagian D.2). Model yang mentranskripsi data latih
        (whisper_model_dataset, large-v3) hanya dicatat di konfigurasi dan tidak dipakai di sini."""
        self.models_dir = Path(models_dir)
        self.cfg = json.loads((self.models_dir / "pipeline_config.json").read_text(encoding="utf-8"))
        if whisper_model:
            self.cfg["whisper_model"] = whisper_model
        self.root = Path(root) if root else self.models_dir.parent
        clf_path = self.models_dir / self.cfg.get("classifier_file", "classifier.joblib")
        self.clf = joblib.load(clf_path) if clf_path.exists() else None
        self.text_cfg = preprocess.TextConfig(**self.cfg.get("text_config", {}))
        self.names = an.load_name_list(self.root / self.cfg.get("daftar_nama", "data/reference/daftar_nama.txt"))
        self._whisper = None

    @property
    def whisper(self):
        if self._whisper is None:
            self._whisper = stt.load_whisper(self.cfg["whisper_model"])
        return self._whisper

    def run(self, audio_path: str | Path, id_rapat: str | None = None, meta: dict | None = None,
            work_dir: str | Path | None = None) -> dict:
        audio_path = Path(audio_path)
        id_rapat = id_rapat or audio_path.stem
        meta = {"id_rapat": id_rapat, **(meta or {})}
        work = Path(work_dir or tempfile.mkdtemp(prefix="notulen_"))

        # 1) preprocessing audio: varian yang terpilih di notebook (Bagian C–D), tanpa trimming -> offset 0
        varian = self.cfg.get("audio_varian", "b")
        wav = work / f"{id_rapat}_{varian}.wav"
        if varian == "mentah":
            if not wav.exists():
                sf.write(str(wav), audio_prep.decode_ffmpeg(Path(audio_path)), audio_prep.SR, subtype="PCM_16")
        else:
            audio_prep.preprocess_variant(Path(audio_path), wav, varian)
        offset = 0.0

        # 2) speech-to-text (cache JSON di work_dir)
        tr = stt.transcribe_file(self.whisper, wav, work / f"{id_rapat}.json", self.cfg["whisper_model"],
                                 offset=offset, id_rapat=id_rapat,
                                 vad_filter=self.cfg.get("whisper_vad_filter", True),
                                 beam_size=self.cfg.get("whisper_beam_size", 5),
                                 initial_prompt=self.cfg.get("initial_prompt"),
                                 pengaman=self.cfg.get("whisper_pengaman"))

        # 2b) buang loop halusinasi, cuplikan putar ulang, dan teks berulang panjang (sama dengan Bagian D.5)
        segs_bersih, _ = quality.bersihkan_segmen(tr["segments"],
                                                  quality.audio_berulang(audio_path, tr["durasi_audio_detik"]))
        tr = {**tr, "segments": segs_bersih}

        # 3) anonimisasi + segmentasi + teks bersih
        segs = [{**s, "text": an.anonymize(s["text"], self.names)[0]} for s in tr["segments"]]
        units = preprocess.merge_segments(segs, **self.cfg.get("segment_params", {}))
        bersih = [preprocess.clean_text(u["text"], self.text_cfg) for u in units]

        # 4) klasifikasi kategori per segmen
        kategori, skor = [None] * len(units), [None] * len(units)
        if self.clf is not None and units:
            from src.classify import confidence
            X = (features.embed_texts([preprocess.light_clean(u["text"]) for u in units], work, self.cfg["embed_model"])
                 if self.cfg.get("classifier_input") == "embedding" else bersih)
            kategori = [str(k) for k in self.clf.predict(X)]
            skor = [float(v) for v in confidence(self.clf, X)]

        # 5) kata kunci (YAKE: tidak butuh korpus lain) + ringkasan TextRank
        teks_baca = preprocess.light_clean(" ".join(s["text"] for s in segs))
        tanpa_stem = preprocess.TextConfig(stemming=False)
        kata_kunci = features.keywords_yake(preprocess.clean_text(teks_baca, tanpa_stem), k=10)
        kalimat = preprocess.sentence_units(segs)
        n = self.cfg.get("summary_n", 8)
        kandidat = summarize.saring_kandidat([k["text"] for k in kalimat])
        if self.cfg.get("summary_method") == "lead_n":
            idx = summarize.lead_n(kandidat, n)
        elif self.cfg.get("summary_method") == "textrank_embedding":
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
                              kata_kunci, [], dist, {"whisper": self.cfg["whisper_model"],
                                                     "classifier": self.cfg.get("classifier_name")})
        segments = [segment_doc(f"{id_rapat}_{i:04d}", id_rapat, u["start"], u["end"], u["text"], b,
                                k, None if s is None else float(s))
                    for i, (u, b, k, s) in enumerate(zip(units, bersih, kategori, skor))]
        return {"meeting": meeting, "segments": segments,
                "notulen_md": summarize.format_notulen(meta, [], kata_kunci, ringkasan)}
