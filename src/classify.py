"""Bagian I: klasifikasi kategori topik segmen rapat."""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from src.features import TFIDF_MAX_DF
from src.utils import read_csv_flexible

# Skema kategori: 5 kategori topik + "lainnya" (kategori sisa) = 6 label. Tiap kategori >= 2 rapat.
# Kata kunci HANYA dipakai untuk kolom saran_kata_kunci / saran_label (membantu pelabelan manual),
# BUKAN label akhir. Kata yang sama-sama sering muncul di beberapa kategori (mis. "zonasi": PPDB vs
# peraturan zonasi tata ruang) sengaja tidak dimasukkan supaya saran tidak rancu.
KATEGORI_SEED = {
    "tata_ruang": ["tata ruang", "rtrw", "rdtr", "pemanfaatan ruang", "alih fungsi", "lahan", "tanah",
                   "pertanahan", "sertifikat", "sertipikat", "bpn", "atr", "agraria", "hgb", "hak guna",
                   "hak milik", "sempadan", "sempadan pantai", "reklamasi", "kawasan", "perizinan", "pbg",
                   "imb", "sengketa", "mafia tanah", "girik", "bidang tanah", "kadaster",
                   "pelanggaran ruang", "penertiban"],
    "infrastruktur": ["infrastruktur", "jalan", "jembatan", "jalan tol", "tol", "transportasi", "angkutan",
                      "bandara", "pelabuhan", "kereta", "lrt", "terminal", "kemacetan", "macet",
                      "perhubungan", "konstruksi", "kontraktor", "tender", "drainase", "irigasi",
                      "bina marga", "bpjt", "rest area", "jalan nasional", "preservasi", "shortcut"],
    "pendidikan": ["pendidikan", "sekolah", "guru", "siswa", "murid", "ppdb", "spmb", "beasiswa", "kurikulum",
                   "sd", "smp", "sma", "smk", "universitas", "kampus", "mahasiswa", "dosen",
                   "tenaga kependidikan", "honorer", "pppk", "sertifikasi", "tunjangan profesi", "kip",
                   "dana bos", "pembelajaran", "madrasah", "paud"],
    "kesehatan": ["kesehatan", "rumah sakit", "rsud", "puskesmas", "dokter", "pasien", "obat", "bpjs kesehatan",
                  "jkn", "stunting", "perawat", "nakes", "tenaga kesehatan", "penyakit", "vaksin",
                  "imunisasi", "gizi", "faskes", "alkes", "tbc", "rabies", "layanan kesehatan", "bidan"],
    "anggaran": ["anggaran", "apbd", "apbn", "belanja", "pendapatan", "pajak", "retribusi", "triliun",
                 "miliar", "rupiah", "silpa", "defisit", "realisasi", "pagu", "fiskal", "keuangan",
                 "pembiayaan", "penerimaan", "utang", "cukai", "efisiensi", "refocusing", "tkd", "dau",
                 "dak", "transfer ke daerah", "postur", "inflasi"],
}
# Kategori sisa (rapat sosial, pariwisata, lingkungan; juga segmen tanpa pokok bahasan). Tanpa kata kunci:
# segmen yang tidak cocok dengan kata kunci mana pun jatuh ke sini. Segmen dari video "lainnya" hanya
# dikoreksi ke kategori lain kalau topik LDA-nya sangat kuat (lihat suggest_labels, p_min_lainnya).
LABEL_LAIN = "lainnya"
# Label untuk segmen tanpa pokok bahasan (salam, perkenalan, tata tertib): tidak dipakai untuk klasifikasi.
LABEL_BUANG = "buang"


# ---------------------------------------------------------------- saran label & file label
def _teks_polos(text: str) -> str:
    return " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())) + " "


def suggest_label(text: str, seeds: dict[str, list[str]] = KATEGORI_SEED) -> tuple[str, int]:
    """Kategori dengan kata kunci seed terbanyak di teks. Tidak ada yang cocok -> lainnya."""
    t = _teks_polos(text)
    skor = {kat: sum(t.count(f" {w} ") for w in kata) for kat, kata in seeds.items()}
    terbaik = max(skor, key=skor.get)
    return (terbaik, skor[terbaik]) if skor[terbaik] > 0 else (LABEL_LAIN, 0)


def parse_topik_video(catatan: str, kategori: list[str]) -> tuple[str | None, str]:
    """Kategori video = bagian PERTAMA kolom `catatan` sebelum "|". Return (kategori atau None, pesan).

    Normalisasi: huruf kecil, ambil bagian sebelum "/" , spasi/strip -> "_"
    ("Infrastruktur/transportasi" -> infrastruktur, "Tata ruang" -> tata_ruang). Bentuk dengan garis bawah
    juga dikenali kalau tidak ambigu ("anggaran_keuangan" -> anggaran). Bagian setelah "|" (mis. "Bali",
    "asal topik: sosial") hanya informasi dan TIDAK dibaca sebagai label. Kalau bagian pertama tidak dikenali,
    pesan peringatan dikembalikan (tidak diam-diam diabaikan).
    """
    pertama = (catatan or "").split("|")[0].strip().lower()
    if not pertama:
        return None, ""
    kata = re.sub(r"^topik\s*[:=]\s*", "", pertama)          # "topik: pendidikan | ..." juga diterima
    kata = re.split(r"[/;,]", kata)[0].strip()
    kata = re.sub(r"[\s-]+", "_", kata)
    if kata in kategori:
        return kata, ""
    hasil = [k for k in kategori if kata in k.split("_")]          # "ruang" -> tata_ruang
    hasil = hasil or [k for k in kategori if k in kata.split("_")]  # "anggaran_keuangan" -> anggaran
    if len(hasil) == 1:
        return hasil[0], ""
    if hasil:
        return None, f"bagian pertama catatan '{pertama}' ambigu: {hasil}"
    return None, f"bagian pertama catatan '{pertama}' bukan kategori yang dikenal {kategori}"


def topic_category_scores(doc_topic: np.ndarray, label_video: list[str | None]) -> pd.DataFrame:
    """skor[t, c] = RATA-RATA bobot topik t pada segmen dari video berkategori c (baris = topik, kolom = kategori).
    Rata-rata, bukan jumlah, supaya kategori yang videonya banyak tidak selalu menang."""
    lv = pd.Series(label_video)
    ada = lv.notna().to_numpy()
    if not ada.any():
        return pd.DataFrame()
    df = pd.DataFrame(doc_topic[ada]).assign(kat=lv[ada].to_numpy())
    return df.groupby("kat").mean().T


def map_topics_to_categories(doc_topic: np.ndarray, label_video: list[str | None]) -> pd.DataFrame:
    """Petakan tiap topik LDA ke kategori video yang paling "memiliki" topik itu (skor tertinggi di
    topic_category_scores). kemurnian = skor kategori terpilih / total skor."""
    skor = topic_category_scores(doc_topic, label_video)
    if skor.empty:
        return pd.DataFrame(columns=["topik", "kategori", "kemurnian"])
    return pd.DataFrame({"topik": skor.index, "kategori": skor.idxmax(axis=1).to_numpy(),
                         "kemurnian": (skor.max(axis=1) / skor.sum(axis=1)).round(3).to_numpy()})


def suggest_labels(texts: list[str], topik_video: list[str | None], doc_topic: np.ndarray | None = None,
                   topic2cat: dict[int, str] | None = None, p_min: float = 0.5, p_min_lainnya: float = 0.8,
                   seeds: dict[str, list[str]] = KATEGORI_SEED, skor_topik: pd.DataFrame | None = None,
                   rasio_maks: float = 0.5) -> pd.DataFrame:
    """Saran label per segmen (BUKAN label akhir):
      - video punya topik dominan (dari catatan) -> saran = topik video;
        dikoreksi ke kategori lain HANYA jika topik LDA dominan segmen itu (bobot >= p_min)
        dipetakan ke kategori yang berbeda (segmen "menyimpang" dari topik videonya).
        Video "lainnya" (kategori sisa) memakai ambang lebih ketat p_min_lainnya: hanya topik yang sangat kuat.
        Kalau skor_topik (topic_category_scores) diberikan, koreksi tv -> c hanya dilakukan bila topik itu KHAS
        kategori c: skor[t, tv] <= rasio_maks * skor[t, c]. Topik yang dimiliki bersama dua kategori (mis. LDA
        menggabungkan kosakata tata ruang & anggaran) tidak dipakai, supaya segmen tidak dikoreksi massal.
      - video tanpa topik di catatan -> saran dari kata kunci (suggest_label).
    Kolom saran_kata_kunci selalu diisi sebagai informasi tambahan untuk pemeriksa.
    """
    baris = []
    for i, (teks, tv) in enumerate(zip(texts, topik_video)):
        kw, kw_skor = suggest_label(teks, seeds)
        saran, sumber = (tv, "topik_video") if tv else (kw, "kata_kunci")
        if tv and doc_topic is not None and topic2cat:
            t = int(doc_topic[i].argmax())
            p = float(doc_topic[i, t])
            c = topic2cat.get(t)
            khas = True
            if skor_topik is not None and c in skor_topik.columns and tv in skor_topik.columns:
                khas = skor_topik.at[t, tv] <= rasio_maks * skor_topik.at[t, c]
            if c and c != tv and khas and p >= (p_min_lainnya if tv == LABEL_LAIN else p_min):
                saran, sumber = c, f"koreksi_lda (topik {t}, bobot {p:.2f})"
        baris.append({"saran_label": saran, "sumber_saran": sumber, "topik_video": tv or "",
                      "saran_kata_kunci": kw if kw_skor else ""})
    return pd.DataFrame(baris)


def write_label_file(seg: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, int]:
    """Tulis data/labels/label_segmen.csv. Isian kolom pelabelan yang SUDAH ada di file (label, perlu_cek
    ya/tidak, alasan_cek, sumber_label) dan urutan barisnya dipertahankan (dicocokkan lewat id_segmen), jadi
    file aman dibuat ulang. Segmen baru (tidak ada di file lama) ditaruh paling atas.
    Kolom `perlu_cek` di `seg` berisi catatan dari tandai_perlu_cek -> masuk ke alasan_cek, perlu_cek = "ya".
    sumber_label "otomatis" = label diisi otomatis dari kategori rapat, kosong = diisi manusia.
    Return (df, jumlah label terisi)."""
    kolom = ["id_segmen", "id_rapat", "start", "end", "teks", "saran_label", "sumber_saran", "topik_video",
             "saran_kata_kunci", "topik_lda", "perlu_cek", "alasan_cek", "sumber_label", "label"]
    df = seg.copy()
    catatan = df["perlu_cek"].fillna("").astype(str) if "perlu_cek" in df.columns else pd.Series("", index=df.index)
    df["alasan_cek"] = catatan.to_numpy()
    df["perlu_cek"] = np.where(catatan != "", "ya", "")
    df["sumber_label"] = ""
    df["label"] = ""
    if path.exists():
        lama = read_csv_flexible(path).drop_duplicates("id_segmen").set_index("id_segmen")
        ada = df["id_segmen"].isin(lama.index).to_numpy()
        for k in ["alasan_cek", "sumber_label", "label", "perlu_cek"]:
            if k not in lama.columns:
                continue
            nilai = df.loc[ada, "id_segmen"].map(lama[k]).fillna("")
            if k == "perlu_cek":        # file lama versi sebelum triase berisi catatan, bukan ya/tidak
                nilai = nilai.where(nilai.isin(["ya", "tidak"]), df.loc[ada, "perlu_cek"])
            df.loc[ada, k] = nilai.to_numpy()
        urutan = {i: n for n, i in enumerate(lama.index)}
        df = df.assign(_u=df["id_segmen"].map(urutan).fillna(-1)).sort_values("_u", kind="stable")
    for k in kolom:
        if k not in df.columns:
            df[k] = ""
    df = df[kolom]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df, int((df["label"].astype(str).str.strip() != "").sum())


def tandai_perlu_cek(id_rapat: list[str], teks: list[str], aturan: dict[str, tuple[str, str]]) -> list[str]:
    """Isi kolom perlu_cek di file label. aturan = {id_rapat: (regex, pesan)}; kosong = tidak ada catatan.
    Pesan memuat kata yang ditemukan supaya mudah dicek. Tidak mengubah saran_label."""
    hasil = []
    for i, t in zip(id_rapat, teks):
        pola, pesan = aturan.get(i, (None, ""))
        kata = sorted({m.lower() for m in re.findall(pola, t, flags=re.I)}) if pola else []
        hasil.append(f"{pesan} [{', '.join(kata)}]" if kata else "")
    return hasil


def load_labels(path: Path, min_per_class: int = 5) -> tuple[pd.DataFrame, list[str]]:
    """Baca label. Label kosong dan label "buang" tidak dipakai. Kategori dengan < min_per_class contoh digabung ke lainnya
    (stratified split & 5-fold CV butuh beberapa contoh per kelas). Return (df berlabel, catatan)."""
    df = read_csv_flexible(path)
    df["label"] = df["label"].str.strip().str.lower().str.replace(r"[\s/-]+", "_", regex=True)
    df = df[df["label"] != ""].copy()
    catatan = []
    n_buang = int((df["label"] == LABEL_BUANG).sum())
    if n_buang:
        catatan.append(f"{n_buang} segmen berlabel '{LABEL_BUANG}' (basa-basi/perkenalan/tata tertib) tidak dipakai "
                       "untuk pelatihan dan evaluasi klasifikasi; segmen itu tetap ada di dataset dan ringkasan.")
        df = df[df["label"] != LABEL_BUANG].copy()
    jumlah = df["label"].value_counts()
    langka = jumlah[jumlah < min_per_class].index.tolist()
    if langka:
        catatan.append(f"Kategori {langka} punya < {min_per_class} contoh -> digabung ke '{LABEL_LAIN}'.")
        df.loc[df["label"].isin(langka), "label"] = LABEL_LAIN
        if (df["label"] == LABEL_LAIN).sum() < min_per_class:      # gabungan pun masih terlalu sedikit
            catatan.append(f"'{LABEL_LAIN}' tetap < {min_per_class} contoh -> segmen tersebut tidak dipakai.")
            df = df[df["label"] != LABEL_LAIN]
    return df, catatan


# ---------------------------------------------------------------- model
class BalancedMultinomialNB(MultinomialNB):
    """MultinomialNB setara class_weight="balanced": MultinomialNB tidak punya opsi itu, jadi tiap segmen
    diberi sample_weight berbanding terbalik dengan jumlah segmen di kelasnya."""

    def fit(self, X, y, sample_weight=None):
        w = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=w if sample_weight is None else w * sample_weight)


def tfidf_candidates(seed: int = 42, max_df: float = TFIDF_MAX_DF) -> dict:
    """Model 1: TF-IDF + tiga classifier klasik (semua berbobot kelas seimbang), dengan grid hyperparameter."""
    tfidf = lambda: TfidfVectorizer(token_pattern=r"(?u)\b\w\w+\b", sublinear_tf=True, min_df=2, max_df=max_df)  # noqa: E731
    return {
        "TF-IDF + LogReg": (Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=3000, random_state=seed, class_weight="balanced"))]),
                            {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__C": [0.5, 2, 8]}),
        "TF-IDF + LinearSVM": (Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(random_state=seed, class_weight="balanced"))]),
                               {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__C": [0.1, 0.5, 2]}),
        "TF-IDF + MultinomialNB": (Pipeline([("tfidf", tfidf()), ("clf", BalancedMultinomialNB())]),
                                   {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__alpha": [0.1, 0.5, 1.0]}),
    }


def embedding_candidates(seed: int = 42) -> dict:
    """Model 2: sentence embedding (dihitung di Bagian G) + classifier linear."""
    return {
        "Embedding + LogReg": (LogisticRegression(max_iter=3000, random_state=seed, class_weight="balanced"),
                               {"C": [0.5, 2, 8]}),
        "Embedding + LinearSVM": (LinearSVC(random_state=seed, class_weight="balanced"), {"C": [0.1, 0.5, 2]}),
    }


def make_cv(y, seed: int = 42, max_splits: int = 5) -> StratifiedKFold:
    n = int(min(max_splits, pd.Series(y).value_counts().min()))
    return StratifiedKFold(n_splits=max(n, 2), shuffle=True, random_state=seed)


def grid_search(estimator, grid, X_train, y_train, cv) -> tuple[object, dict]:
    t0 = time.perf_counter()
    gs = GridSearchCV(estimator, grid, cv=cv, scoring="f1_macro", n_jobs=1)
    gs.fit(X_train, y_train)
    info = {"cv_f1_macro": round(gs.best_score_, 4),
            "cv_f1_macro_std": round(float(gs.cv_results_["std_test_score"][gs.best_index_]), 4),
            "param_terbaik": str(gs.best_params_), "waktu_tuning_detik": round(time.perf_counter() - t0, 2)}
    # waktu latih = satu kali fit dengan parameter terbaik (bukan seluruh grid)
    t1 = time.perf_counter()
    best = gs.best_estimator_.fit(X_train, y_train)
    info["waktu_latih_detik"] = round(time.perf_counter() - t1, 3)
    return best, info


def metrics_from_pred(y_test, y_pred, labels: list[str]) -> dict:
    """Metrik lengkap dari label sebenarnya & prediksi."""
    m = {
        "akurasi": accuracy_score(y_test, y_pred),
        "presisi_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "presisi_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    m = {k: round(float(v), 4) for k, v in m.items()}
    m["confusion_matrix"] = confusion_matrix(y_test, y_pred, labels=labels)
    return m


def evaluate(model, X_test, y_test, labels: list[str]) -> tuple[dict, np.ndarray]:
    """Prediksi data uji + metrik + waktu inferensi per sampel."""
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    dt = time.perf_counter() - t0
    m = metrics_from_pred(y_test, y_pred, labels)
    m["inferensi_ms_per_sampel"] = round(1000 * dt / max(len(y_test), 1), 4)
    return m, y_pred


def evaluate_leave_one_meeting_out(estimator, X, y, groups, labels: list[str]) -> tuple[dict, np.ndarray, pd.DataFrame]:
    """Evaluasi "satu rapat utuh disisihkan" (LeaveOneGroupOut, grup = id_rapat).

    Untuk setiap rapat: model (dengan hyperparameter yang sama) dilatih ulang pada SEMUA rapat lain,
    lalu memprediksi seluruh segmen rapat yang disisihkan. Prediksi dari semua putaran digabung, lalu metrik
    dihitung sekali. Ini meniru pemakaian nyata: model menghadapi rapat yang belum pernah dilihat, jadi tidak
    bisa "menghafal" kosakata khas satu rapat (nama perusahaan, nama program, dll.).
    """
    from sklearn.base import clone
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    t0 = time.perf_counter()
    y_pred = cross_val_predict(clone(estimator), X, y, groups=groups, cv=LeaveOneGroupOut(), n_jobs=1)
    m = metrics_from_pred(y, y_pred, labels)
    m["waktu_logo_detik"] = round(time.perf_counter() - t0, 2)
    per_rapat = (pd.DataFrame({"id_rapat": groups, "label": y, "prediksi": y_pred})
                 .assign(benar=lambda d: d["label"] == d["prediksi"])
                 .groupby("id_rapat")
                 .agg(jumlah_segmen=("benar", "size"), akurasi=("benar", "mean"),
                      label_dominan=("label", lambda s: s.value_counts().index[0]),
                      prediksi_dominan=("prediksi", lambda s: s.value_counts().index[0]))
                 .reset_index())
    return m, y_pred, per_rapat


def uji_rapat_mirip(estimator, X, y, groups, rapat_mirip: list[str], label: str) -> pd.DataFrame:
    """Seberapa besar skor sebuah kategori terbantu oleh rapat yang mirip (pembicara/kanal/pansus sama)?

    Untuk tiap rapat di rapat_mirip (data uji), model dilatih ulang dengan tiga pilihan rapat berlabel sama:
      semua         : LOMO biasa
      tanpa kembar  : rapat mirip lain ikut disisihkan (= disisihkan bersamaan)
      hanya kembar  : rapat berlabel sama yang TIDAK mirip yang disisihkan
    "tanpa kembar" vs "hanya kembar" adalah perbandingan adil: jumlah rapat latihnya setara, yang berbeda
    hanya kemiripannya. "semua" vs "tanpa kembar" saja tercampur efek berkurangnya data latih.
    Angka = porsi segmen berlabel `label` di rapat uji yang diprediksi benar (recall)."""
    from sklearn.base import clone
    y, groups = np.asarray(y, dtype=object), np.asarray(groups, dtype=object)
    dominan = pd.Series(y).groupby(groups).agg(lambda s: s.value_counts().index[0])
    lain = [g for g in dominan.index[dominan == label] if g not in rapat_mirip]
    baris = []
    for uji in [r for r in rapat_mirip if r in set(groups)]:
        kembar = [r for r in rapat_mirip if r != uji and r in set(groups)]
        te = (groups == uji) & (y == label)
        if not te.any():
            continue
        r = {"rapat_uji": uji, "segmen_uji": int(te.sum())}
        for nama, buang in [("semua", []), ("tanpa kembar", kembar), ("hanya kembar", lain)]:
            tr = ~np.isin(groups, [uji, *buang])
            ada = (y[tr] == label).any() and (nama == "semua" or buang)
            r[nama] = round(float((clone(estimator).fit(X[tr], y[tr]).predict(X[te]) == label).mean()), 3) if ada else np.nan
        baris.append(r)
    return pd.DataFrame(baris)


def top_features_per_class(model, labels: list[str], k: int = 10) -> pd.DataFrame:
    """Kata dengan bobot terbesar per kelas untuk model TF-IDF (LogReg/LinearSVM: koefisien;
    MultinomialNB: log-probabilitas relatif). Membantu melihat apakah model bergantung pada kata
    khas satu rapat (nama perusahaan/lokasi) atau kata topik yang umum."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    terms = vec.get_feature_names_out()
    if hasattr(clf, "coef_"):
        W = clf.coef_ if clf.coef_.shape[0] > 1 else np.vstack([-clf.coef_[0], clf.coef_[0]])
    else:
        W = clf.feature_log_prob_ - clf.feature_log_prob_.mean(axis=0)
    return pd.DataFrame({kelas: [terms[j] for j in W[i].argsort()[::-1][:k]]
                         for i, kelas in enumerate(clf.classes_)})


def bandingkan_stopword_lisan(classifier: str, teks: dict, y, groups, idx_train, idx_test, labels: list[str], cv,
                              seed: int = 42, max_df: float = TFIDF_MAX_DF) -> tuple[pd.DataFrame, dict]:
    """Pengaruh stopword lisan dan max_df, dipisah satu per satu (ablasi 2 x 2) untuk satu classifier TF-IDF.

    teks: {varian: {"sebelum": array teks tanpa stopword lisan, "sesudah": array teks dengan stopword lisan}}.
    Hyperparameter di-tuning ULANG untuk tiap kondisi supaya kondisi "sebelum" tidak dirugikan oleh
    parameter yang dipilih untuk kondisi "sesudah". Return: (tabel skor, {(varian, kondisi): model})."""
    KONDISI = [("sebelum", "sebelum", 1.0), ("+ max_df saja", "sebelum", max_df),
               ("+ stopword lisan saja", "sesudah", 1.0), ("sesudah (keduanya)", "sesudah", max_df)]
    baris, model = [], {}
    for varian, versi in teks.items():
        for nama, kunci, mdf in KONDISI:
            X = versi[kunci]
            est, grid = tfidf_candidates(seed, mdf)[classifier]
            best, info = grid_search(est, grid, X[idx_train], y[idx_train], cv)
            m, _ = evaluate(best, X[idx_test], y[idx_test], labels)
            m_lomo, _, _ = evaluate_leave_one_meeting_out(best, X, y, groups, labels)
            model[(varian, nama)] = best
            baris.append({"varian": varian, "kondisi": nama,
                          "ukuran_vocabulary": len(best.named_steps["tfidf"].vocabulary_),
                          "cv_f1_macro": info["cv_f1_macro"], "f1_macro_acak": m["f1_macro"],
                          "f1_macro_LOMO": m_lomo["f1_macro"], "akurasi_LOMO": m_lomo["akurasi"]})
    return pd.DataFrame(baris), model


def confidence(model, X) -> np.ndarray:
    """Skor keyakinan prediksi (0–1). LogReg/NB: probabilitas maksimum.
    SVM tidak punya probabilitas -> softmax dari decision_function (perkiraan, bukan probabilitas terkalibrasi)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X).max(axis=1)
    d = model.decision_function(X)
    if d.ndim == 1:
        d = np.c_[-d, d]
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).max(axis=1)
