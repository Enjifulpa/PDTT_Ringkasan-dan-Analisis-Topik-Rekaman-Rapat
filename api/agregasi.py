"""Pipeline agregasi MongoDB untuk dashboard (GET /statistik/topik) dan pencarian rapat (GET /rapat).

Bentuk keluaran mengikuti docs/kontrak_api.md. Semua hitungan dikerjakan MongoDB (aggregate); Python hanya
menyusun teks rekomendasi dari angka hasil agregasi.

Coba dari folder proyek:  python -m api.agregasi            (ringkasan dashboard)
                          python -m api.agregasi tanah       (pencarian)
"""
from __future__ import annotations

import re
import sys
from datetime import date, datetime, timedelta, timezone

from pymongo.database import Database

from src import preprocess as pp

AMBANG_KEYAKINAN = 0.5           # skor_keyakinan < ambang -> segmen perlu dicek
AMBANG_PERSEN_RENDAH = 20        # rekomendasi "keyakinan_rendah" muncul kalau >= 20% segmen di bawah ambang
KATEGORI_SISA = "lainnya"
TANPA_STEM = pp.TextConfig(stemming=False)


# ---------------------------------------------------------------- bantu
def jam(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def pct(x: float) -> str:
    return f"{x:.1f}%".replace(".", ",")


def _tanggal(s: str | date | None, akhir: bool = False) -> datetime | None:
    if s is None or s == "":
        return None
    d = s if isinstance(s, date) else date.fromisoformat(str(s))
    dt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    return dt + timedelta(days=1) if akhir else dt


def filter_rapat(dari=None, sampai=None, kategori=None) -> dict:
    """$match untuk koleksi meetings. `sampai` inklusif (sampai akhir hari itu)."""
    f: dict = {"status": "selesai"}
    rentang = {}
    if dari:
        rentang["$gte"] = _tanggal(dari)
    if sampai:
        rentang["$lt"] = _tanggal(sampai, akhir=True)
    if rentang:
        f["tanggal"] = rentang
    if kategori:
        f["kategori_utama"] = kategori
    return f


def _filter_echo(dari, sampai, kategori) -> dict:
    return {"dari": str(dari) if dari else None, "sampai": str(sampai) if sampai else None, "kategori": kategori}


TANGGAL_TEKS = {"$cond": [{"$eq": [{"$type": "$tanggal"}, "date"]},
                          {"$dateToString": {"format": "%Y-%m-%d", "date": "$tanggal"}}, None]}


# ---------------------------------------------------------------- pipeline dashboard
def pipeline_rapat(filter_m: dict) -> list[dict]:
    """meetings -> ringkasan, kategori utama per rapat, topik per rapat, tren tahunan, rapat tanpa tanggal."""
    return [
        {"$match": filter_m},
        {"$facet": {
            "ringkasan": [{"$group": {"_id": None, "jumlah_rapat": {"$sum": 1},
                                      "total_durasi_detik": {"$sum": "$durasi_detik"}}}],
            "topik_per_rapat": [
                {"$sort": {"_id": 1}},
                {"$project": {"_id": 0, "id_rapat": "$_id", "judul": 1, "tanggal": TANGGAL_TEKS, "kategori_utama": 1,
                              "topik_dominan": {"$ifNull": [{"$first": "$topik_dominan"}, None]}}}],
            "tren_tahunan": [
                {"$match": {"tanggal": {"$type": "date"}}},
                {"$group": {"_id": {"tahun": {"$toString": {"$year": "$tanggal"}}, "kategori": "$kategori_utama"},
                            "n": {"$sum": 1}}},
                {"$sort": {"n": -1, "_id.kategori": 1}},
                {"$group": {"_id": "$_id.tahun", "jumlah_rapat": {"$sum": "$n"},
                            "kategori_utama": {"$push": {"k": {"$ifNull": ["$_id.kategori", "tanpa_kategori"]},
                                                         "v": "$n"}}}},
                {"$sort": {"_id": 1}},
                {"$project": {"_id": 0, "tahun": "$_id", "jumlah_rapat": 1,
                              "kategori_utama": {"$arrayToObject": "$kategori_utama"}}}],
            "tanpa_tanggal": [{"$match": {"tanggal": {"$not": {"$type": "date"}}}}, {"$sort": {"_id": 1}},
                              {"$project": {"_id": 1}}],
        }},
    ]


def pipeline_segmen(id_rapat: list[str]) -> list[dict]:
    """segments -> jumlah segmen, sebaran kategori (+ jumlah rapat yang kategori utamanya itu), skor keyakinan."""
    return [
        {"$match": {"id_rapat": {"$in": id_rapat}}},
        {"$facet": {
            "jumlah": [{"$count": "n"}],
            "kategori": [
                {"$match": {"kategori_prediksi": {"$ne": None}}},
                {"$group": {"_id": "$kategori_prediksi", "jumlah_segmen": {"$sum": 1}}},
                {"$lookup": {"from": "meetings", "localField": "_id", "foreignField": "kategori_utama",
                             "pipeline": [{"$match": {"_id": {"$in": id_rapat}}}, {"$count": "n"}], "as": "utama"}},
                {"$setWindowFields": {"output": {"total": {"$sum": "$jumlah_segmen",
                                                           "window": {"documents": ["unbounded", "unbounded"]}}}}},
                {"$project": {"_id": 0, "kategori": "$_id", "jumlah_segmen": 1,
                              "persen": {"$round": [{"$multiply": [100, {"$divide": ["$jumlah_segmen", "$total"]}]}, 1]},
                              "jumlah_rapat_utama": {"$ifNull": [{"$first": "$utama.n"}, 0]}}},
                {"$sort": {"jumlah_segmen": -1, "kategori": 1}}],
            "keyakinan": [
                {"$match": {"skor_keyakinan": {"$ne": None}}},
                {"$group": {"_id": None, "dinilai": {"$sum": 1},
                            "rendah": {"$sum": {"$cond": [{"$lt": ["$skor_keyakinan", AMBANG_KEYAKINAN]}, 1, 0]}}}}],
        }},
    ]


def pipeline_topik(id_rapat: list[str], jumlah_segmen: int) -> list[dict]:
    """topik (model aplikasi) -> jumlah segmen yang topik dominannya topik itu + rapat yang didominasi topik itu."""
    return [
        {"$lookup": {"from": "segments", "localField": "_id", "foreignField": "topik",
                     "pipeline": [{"$match": {"id_rapat": {"$in": id_rapat}}}, {"$count": "n"}], "as": "seg"}},
        {"$lookup": {"from": "meetings", "let": {"t": "$_id"},
                     "pipeline": [{"$match": {"_id": {"$in": id_rapat}}},
                                  {"$match": {"$expr": {"$eq": [{"$first": "$topik_dominan.topik"}, "$$t"]}}},
                                  {"$sort": {"_id": 1}}, {"$project": {"_id": 1}}], "as": "dom"}},
        {"$set": {"jumlah_segmen": {"$ifNull": [{"$first": "$seg.n"}, 0]}}},
        {"$project": {"_id": 0, "topik": "$_id", "nama": 1, "kata_kunci": {"$slice": ["$kata_kunci", 8]},
                      "jumlah_segmen": 1,
                      "persen": {"$round": [{"$multiply": [100, {"$divide": ["$jumlah_segmen",
                                                                             max(jumlah_segmen, 1)]}]}, 1]},
                      "jumlah_rapat_dominan": {"$size": "$dom"}, "rapat_dominan": "$dom._id"}},
        {"$sort": {"jumlah_segmen": -1, "topik": 1}},
    ]


def rekomendasi(topik: list[dict], kategori: list[dict], keyakinan: dict, tanpa_tanggal: list[str]) -> list[dict]:
    """Aturan sederhana dan deterministik (docs/kontrak_api.md, bagian 3)."""
    rek = []
    if topik and topik[0]["jumlah_segmen"] > 0:
        t0 = topik[0]
        rek.append({"jenis": "topik_teratas", "tingkat": "info",
                    "judul": f"Topik paling sering dibahas: {t0['nama']}",
                    "pesan": f"{pct(t0['persen'])} segmen membahas topik ini; dominan di rapat "
                             f"{', '.join(t0['rapat_dominan']) or '-'}.",
                    "tautan": f"/rapat?q={t0['kata_kunci'][0]}" if t0["kata_kunci"] else None})
    lintas = [t for t in topik if t["jumlah_rapat_dominan"] >= 2]
    if lintas:
        rek.append({"jenis": "isu_lintas_rapat", "tingkat": "info",
                    "judul": f"{len(lintas)} topik dibahas di lebih dari satu rapat",
                    "pesan": "; ".join(f"{t['nama']} ({', '.join(t['rapat_dominan'])})" for t in lintas[:4]) + ".",
                    "tautan": None})
    if kategori:
        k0 = next((k for k in kategori if k["kategori"] != KATEGORI_SISA), kategori[0])
        rek.append({"jenis": "kategori_terbanyak", "tingkat": "info",
                    "judul": f"Kategori terbanyak: {k0['kategori']}",
                    "pesan": f"{pct(k0['persen'])} segmen diprediksi {k0['kategori']} ({k0['jumlah_rapat_utama']} rapat).",
                    "tautan": f"/rapat?kategori={k0['kategori']}"})
    if keyakinan["persen"] >= AMBANG_PERSEN_RENDAH:
        rek.append({"jenis": "keyakinan_rendah", "tingkat": "perhatian",
                    "judul": f"{pct(keyakinan['persen'])} segmen berkeyakinan rendah",
                    "pesan": f"{keyakinan['segmen_keyakinan_rendah']} segmen punya skor keyakinan < "
                             f"{str(AMBANG_KEYAKINAN).replace('.', ',')}. Periksa kategorinya sebelum dipakai untuk "
                             "laporan; kalau banyak yang salah, tambah label dan latih ulang model.",
                    "tautan": None})
    if tanpa_tanggal:
        rek.append({"jenis": "metadata_kurang", "tingkat": "perhatian",
                    "judul": f"{len(tanpa_tanggal)} rapat tanpa tanggal",
                    "pesan": f"Rapat {', '.join(tanpa_tanggal)} tidak masuk grafik tren.", "tautan": None})
    return rek


def statistik_topik(db: Database, dari=None, sampai=None, kategori=None) -> dict:
    """Isi respons GET /statistik/topik."""
    filter_m = filter_rapat(dari, sampai, kategori)
    r = next(db.meetings.aggregate(pipeline_rapat(filter_m)))
    id_rapat = [x["id_rapat"] for x in r["topik_per_rapat"]]
    s = next(db.segments.aggregate(pipeline_segmen(id_rapat)))
    n_seg = s["jumlah"][0]["n"] if s["jumlah"] else 0
    topik = list(db.topik.aggregate(pipeline_topik(id_rapat, n_seg)))
    model = db.topik.find_one({}, {"model": 1})

    k = s["keyakinan"][0] if s["keyakinan"] else {"dinilai": 0, "rendah": 0}
    keyakinan = {"ambang": AMBANG_KEYAKINAN, "segmen_keyakinan_rendah": k["rendah"],
                 "persen": round(100 * k["rendah"] / max(k["dinilai"], 1), 1)}
    ring = r["ringkasan"][0] if r["ringkasan"] else {"jumlah_rapat": 0, "total_durasi_detik": 0}
    tanpa_tgl = [x["_id"] for x in r["tanpa_tanggal"]]
    urut = ("id_rapat", "judul", "tanggal", "kategori_utama", "topik_dominan")
    r["topik_per_rapat"] = [{k: x.get(k) for k in urut} for x in r["topik_per_rapat"]]
    return {"filter": _filter_echo(dari, sampai, kategori),
            "ringkasan": {"jumlah_rapat": ring["jumlah_rapat"],
                          "total_durasi_menit": round(ring["total_durasi_detik"] / 60, 1), "jumlah_segmen": n_seg},
            "model_topik": model["model"] if model else None,
            "topik": topik, "kategori": s["kategori"], "topik_per_rapat": r["topik_per_rapat"],
            "tren_tahunan": r["tren_tahunan"], "keyakinan": keyakinan,
            "rekomendasi": rekomendasi(topik, s["kategori"], keyakinan, tanpa_tgl),
            "dibuat_pada": datetime.now(timezone.utc).isoformat(timespec="seconds")}


# ---------------------------------------------------------------- pencarian
def istilah_cari(q: str) -> tuple[list[str], list[str], str]:
    """Kata asli (huruf kecil) + kata dasar hasil stemming + string $search untuk text index.

    Kata dasar dicocokkan ke field teks_bersih, jadi "tanahnya" tetap menemukan segmen tentang "tanah".
    Frasa dalam tanda kutip ("anggaran pendidikan") diteruskan apa adanya ke MongoDB.
    """
    frasa = [f.strip().lower() for f in re.findall(r'"([^"]+)"', q) if f.strip()]
    asli = list(dict.fromkeys(pp.clean_tokens(q, TANPA_STEM)))    # preprocessing sama, tanpa stemming
    if not asli:                                                  # isinya stopword semua: pakai apa adanya
        asli = [w for w in re.findall(r"[a-z]+", q.lower()) if len(w) > 1]
    dasar = list(dict.fromkeys(pp.clean_tokens(q)))
    search = " ".join([f'"{f}"' for f in frasa] + list(dict.fromkeys(asli + dasar)))
    return asli, dasar, search


def kata_cocok(teks: str, asli: list[str], dasar: list[str]) -> list[str]:
    """Kata di teks yang cocok dengan pencarian (untuk disorot web), huruf kecil, tanpa duplikat."""
    # stemming Sastrawi lambat: hanya kata yang memuat potongan kata dasar (tanpa huruf pertama, karena awalan me-/pe-
    # bisa meluluhkan huruf pertama: "memukul" -> "pukul") yang di-stem
    potongan = [d[1:] if len(d) > 3 else d for d in dasar]
    hasil = set()
    for w in set(re.findall(r"\w+", teks.lower())):
        if w in asli or (len(w) > 1 and any(x in w for x in potongan) and pp.stem_word(w) in dasar):
            hasil.add(w)
    return sorted(hasil)


def cuplikan(teks: str, cocok: list[str], n_kata: int = 40) -> str:
    """Potongan ±n_kata di sekitar kata cocok pertama (… menandai teks yang dipotong)."""
    kata = teks.split()
    if len(kata) <= n_kata:
        return teks
    i = next((j for j, w in enumerate(kata) if re.sub(r"\W", "", w.lower()) in cocok), 0)
    a = max(0, min(i - n_kata // 3, len(kata) - n_kata))
    return ("… " if a > 0 else "") + " ".join(kata[a:a + n_kata]) + (" …" if a + n_kata < len(kata) else "")


PROYEKSI_RINGKAS = {"_id": 0, "id_rapat": "$_id", "judul": 1, "tanggal": TANGGAL_TEKS, "instansi_unit": 1,
                    "durasi_detik": 1, "kategori_utama": 1,
                    "topik_dominan": {"$slice": ["$topik_dominan", 1]}, "kata_kunci": {"$slice": ["$kata_kunci", 5]},
                    "ringkasan_singkat": {"$slice": ["$ringkasan.teks", 3]}}
KUNCI_RINGKAS = ["id_rapat", "judul", "tanggal", "instansi_unit", "durasi_detik", "kategori_utama", "topik_dominan",
                 "kata_kunci", "ringkasan_singkat"]


def _urut(d: dict) -> dict:
    """MongoDB menaruh field hasil hitungan di belakang; susun ulang sesuai urutan di kontrak."""
    return {k: d.get(k) for k in KUNCI_RINGKAS}


def pipeline_cari_segmen(search: str, id_rapat: list[str]) -> list[dict]:
    """segments -> per rapat: total skor teks, jumlah segmen cocok, 3 segmen terbaik."""
    return [
        {"$match": {"$text": {"$search": search}, "id_rapat": {"$in": id_rapat}}},
        {"$set": {"skor": {"$meta": "textScore"}}},
        {"$sort": {"skor": -1, "start": 1}},
        {"$group": {"_id": "$id_rapat", "skor": {"$sum": "$skor"}, "jumlah_segmen_cocok": {"$sum": 1},
                    "cuplikan": {"$push": {"id_segmen": "$_id", "start": "$start", "teks": "$teks",
                                           "kategori": "$kategori_prediksi"}}}},
        {"$project": {"skor": 1, "jumlah_segmen_cocok": 1, "cuplikan": {"$slice": ["$cuplikan", 3]}}},
    ]


def cari_rapat(db: Database, q: str | None = None, kategori=None, dari=None, sampai=None,
               halaman: int = 1, per_halaman: int = 10) -> dict:
    """Isi respons GET /rapat. Tanpa q: semua rapat, terbaru dulu. Dengan q: urut skor_relevansi."""
    per_halaman = max(1, min(int(per_halaman), 50))
    halaman = max(1, int(halaman))
    filter_m = filter_rapat(dari, sampai, kategori)
    lewati = (halaman - 1) * per_halaman

    def respons(total: int, hasil: list[dict]) -> dict:
        return {"q": q or None, "filter": _filter_echo(dari, sampai, kategori), "total": total,
                "halaman": halaman, "per_halaman": per_halaman, "hasil": hasil}

    if not (q and q.strip()):
        total = db.meetings.count_documents(filter_m)
        hasil = [_urut(d) for d in db.meetings.aggregate([{"$match": filter_m}, {"$sort": {"tanggal": -1, "_id": 1}},
                                                          {"$skip": lewati}, {"$limit": per_halaman},
                                                          {"$project": PROYEKSI_RINGKAS}])]
        return respons(total, hasil)

    asli, dasar, search = istilah_cari(q)
    if not search.strip():
        return respons(0, [])
    id_rapat = [d["_id"] for d in db.meetings.find(filter_m, {"_id": 1})]
    skor_rapat = {d["_id"]: d["skor"] for d in db.meetings.aggregate([
        {"$match": {"$text": {"$search": search}, **filter_m}}, {"$project": {"skor": {"$meta": "textScore"}}}])}
    per_seg = {d["_id"]: d for d in db.segments.aggregate(pipeline_cari_segmen(search, id_rapat))}

    urutan = sorted(set(skor_rapat) | set(per_seg),
                    key=lambda i: (-(skor_rapat.get(i, 0) + per_seg.get(i, {}).get("skor", 0)), i))
    halaman_ini = urutan[lewati:lewati + per_halaman]
    ringkas = {d["id_rapat"]: _urut(d) for d in db.meetings.aggregate([{"$match": {"_id": {"$in": halaman_ini}}},
                                                                 {"$project": PROYEKSI_RINGKAS}])}
    hasil = []
    for i in halaman_ini:
        s = per_seg.get(i, {"skor": 0, "jumlah_segmen_cocok": 0, "cuplikan": []})
        cup = []
        for c in s["cuplikan"]:
            cocok = kata_cocok(c["teks"], asli, dasar)
            cup.append({"id_segmen": c["id_segmen"], "start": c["start"], "waktu": jam(c["start"]),
                        "teks": cuplikan(c["teks"], cocok), "kata_cocok": cocok, "kategori": c["kategori"]})
        hasil.append(ringkas[i] | {"skor_relevansi": round(skor_rapat.get(i, 0) + s["skor"], 3),
                                   "jumlah_segmen_cocok": s["jumlah_segmen_cocok"], "cuplikan": cup})
    return respons(len(urutan), hasil)


# ---------------------------------------------------------------- detail & status satu rapat
def pipeline_detail(id_rapat: str) -> list[dict]:
    """meetings + segments (join) -> objek Rapat."""
    return [
        {"$match": {"_id": id_rapat}},
        {"$lookup": {"from": "segments", "localField": "_id", "foreignField": "id_rapat",
                     "pipeline": [{"$sort": {"start": 1}},
                                  {"$project": {"_id": 0, "id_segmen": "$_id", "start": 1, "end": 1, "teks": 1,
                                                "kategori": "$kategori_prediksi", "skor_keyakinan": 1}}],
                     "as": "segmen"}},
    ]


def _kategori_list(dist: dict) -> list[dict]:
    total = sum(dist.values()) or 1
    return [{"kategori": k, "jumlah_segmen": v, "persen": round(100 * v / total, 1)}
            for k, v in sorted(dist.items(), key=lambda x: -x[1])]


def _iso(dt) -> str | None:
    """Waktu disimpan UTC; ditampilkan dalam zona waktu lokal server (mis. +08:00)."""
    return dt.astimezone().isoformat(timespec="seconds") if isinstance(dt, datetime) else dt


def objek_rapat(m: dict, metode_ringkasan: str | None = None) -> dict:
    segmen = [{**s, "waktu": jam(s["start"]),
               "perlu_dicek": s.get("skor_keyakinan") is not None and s["skor_keyakinan"] < AMBANG_KEYAKINAN}
              for s in m.get("segmen", [])]
    segmen = [{k: s.get(k) for k in ("id_segmen", "start", "end", "waktu", "teks", "kategori", "skor_keyakinan",
                                     "perlu_dicek")} for s in segmen]
    model = dict(m.get("model") or {})
    model.setdefault("ringkasan", metode_ringkasan)
    return {
        "id_rapat": m["_id"], "status": "selesai",
        "judul": m.get("judul") or None,
        "tanggal": m["tanggal"].strftime("%Y-%m-%d") if isinstance(m.get("tanggal"), datetime) else None,
        "instansi_unit": m.get("instansi_unit") or None, "sumber": m.get("sumber"),
        "durasi_detik": m.get("durasi_detik"), "kategori_utama": m.get("kategori_utama"),
        "kategori_distribusi": _kategori_list(m.get("kategori_distribusi") or {}),
        "topik_dominan": m.get("topik_dominan") or [], "kata_kunci": m.get("kata_kunci") or [],
        "ringkasan": [{**k, "waktu": jam(k["start"])} for k in m.get("ringkasan") or []],
        "transkrip": m.get("transkrip") or "",
        "jumlah_segmen": len(segmen), "segmen_perlu_dicek": sum(s["perlu_dicek"] for s in segmen),
        "segmen": segmen,
        "model": {k: model.get(k) for k in ("whisper", "klasifikasi", "topik", "ringkasan")},
        "dibuat_pada": _iso(m.get("dibuat_pada")),
    }


def objek_status(db: Database, m: dict) -> dict:
    """Objek status untuk rapat yang antre / diproses / gagal."""
    from api.pekerja import URUTAN_TAHAP, perkiraan_detik
    st = m["status"]
    hasil = {"id_rapat": m["_id"], "status": st}
    if st in ("diproses", "gagal") and m.get("tahap"):
        hasil |= {"tahap": m["tahap"], "tahap_ke": URUTAN_TAHAP.index(m["tahap"]) + 1,
                  "jumlah_tahap": len(URUTAN_TAHAP)}
    if st == "diproses":
        hasil["progres_persen"] = m.get("progres_persen", 0)
        sisa = perkiraan_detik(m.get("durasi_detik", 0)) * (1 - m.get("progres_persen", 0) / 100)
        hasil["perkiraan_selesai_detik"] = int(round(sisa))
    if st == "antre":
        depan = list(db.meetings.find({"status": {"$in": ["antre", "diproses"]},
                                       "dibuat_pada": {"$lt": m["dibuat_pada"]}},
                                      {"status": 1, "durasi_detik": 1, "progres_persen": 1}))
        tunggu = sum(perkiraan_detik(d.get("durasi_detik", 0)) * (1 - d.get("progres_persen", 0) / 100) for d in depan)
        hasil |= {"posisi_antrean": sum(d["status"] == "antre" for d in depan) + 1, "progres_persen": 0,
                  "perkiraan_selesai_detik": int(round(tunggu + perkiraan_detik(m.get("durasi_detik", 0))))}
    if st == "gagal":
        hasil["error"] = m.get("error") or {"status": 500, "kode": "KESALAHAN_SERVER", "pesan": "Proses gagal.",
                                            "detail": {}}
    if m.get("berkas"):
        hasil["berkas"] = m["berkas"]
    return hasil | {"tautan_status": f"/rapat/{m['_id']}", "dibuat_pada": _iso(m.get("dibuat_pada"))}


def detail_rapat(db: Database, id_rapat: str, metode_ringkasan: str | None = None) -> dict | None:
    """Isi respons GET /rapat/{id_rapat}: objek Rapat (selesai) atau objek status. None = tidak ada."""
    m = db.meetings.find_one({"_id": id_rapat}, {"_id": 1, "status": 1})
    if m is None:
        return None
    if m.get("status", "selesai") != "selesai":
        return objek_status(db, db.meetings.find_one({"_id": id_rapat}))
    return objek_rapat(next(db.meetings.aggregate(pipeline_detail(id_rapat))), metode_ringkasan)


if __name__ == "__main__":
    import json

    from api.db import get_db
    db = get_db()
    if len(sys.argv) > 1:
        print(json.dumps(cari_rapat(db, " ".join(sys.argv[1:]), per_halaman=3), ensure_ascii=False, indent=1)[:4000])
    else:
        st = statistik_topik(db)
        print(json.dumps({k: st[k] for k in ("ringkasan", "model_topik", "keyakinan", "rekomendasi")},
                         ensure_ascii=False, indent=1))
