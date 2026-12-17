"""Bagian E: anonimisasi data pribadi di transkrip.

Yang diganti:
  - nama dari data/reference/daftar_nama.txt                      -> [NAMA]
  - sapaan + kata berhuruf kapital ("Pak Wayan Sudarta", "Bu Ketut") -> "Pak [NAMA]"
  - NIK (16 digit)                                                  -> [NIK]
  - nomor HP Indonesia (08.., +628.., 628..)                        -> [NOHP]
  - email                                                           -> [EMAIL]
Jabatan ("Pak Ketua", "Bu Kadis", "Bapak Gubernur") TIDAK diganti karena bukan data pribadi dan
penting untuk memahami isi rapat.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

SAPAAN = ["Bapak", "Pak", "Ibu", "Bu", "Saudara", "Saudari", "Sdr", "Sdri", "Bli", "Mbok", "Mas", "Mbak",
          "Dokter", "Dr", "Prof", "Kak", "Dik", "Haji", "Hj"]
# gelar/nama depan khas Bali yang hampir selalu diikuti nama orang
NAMA_DEPAN_BALI = ["I Gusti Ngurah", "I Gusti Ayu", "I Gusti Agung", "I Gusti", "Anak Agung", "Ida Bagus",
                   "Ida Ayu", "Cokorda", "I Dewa", "I Made", "I Wayan", "I Nyoman", "I Ketut", "I Putu",
                   "I Kadek", "I Komang", "I Gede", "Ni Made", "Ni Wayan", "Ni Nyoman", "Ni Ketut", "Ni Luh",
                   "Ni Putu", "Ni Kadek", "Ni Komang"]
# kata setelah sapaan yang merupakan jabatan/peran, bukan nama
JABATAN = {"ketua", "wakil", "sekretaris", "sekda", "kepala", "kadis", "kabid", "kasubag", "gubernur",
           "wagub", "bupati", "walikota", "wali", "menteri", "dewan", "pimpinan", "anggota", "direktur",
           "dirut", "camat", "lurah", "perbekel", "bendesa", "kapolda", "kapolres", "dandim", "kajati",
           "kajari", "presiden", "rektor", "dekan", "komisi", "fraksi", "pansus", "dinas", "kelian",
           "plt", "pj", "staf", "tim", "panitia", "pemerintah", "kabag", "kasi", "inspektur", "asisten",
           "koordinator", "moderator", "narasumber", "pembicara", "kapten", "jenderal", "kolonel",
           "semua", "sekalian", "yang", "dan", "para", "beserta", "sudah", "tadi", "nanti"}
JABATAN |= {s.lower() for s in SAPAAN}                # "Bapak Ibu sekalian" bukan nama

POLA_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
POLA_NIK = re.compile(r"\b\d{16}\b")
POLA_HP = re.compile(r"(?<!\d)(?:\+62|62|0)\s?8\d{1,2}[-\s]?\d{3,4}[-\s]?\d{3,5}(?!\d)")
_KATA_KAPITAL = r"[A-Z][a-zA-Z']+"


def load_name_list(path: Path) -> list[str]:
    """Satu nama per baris; baris kosong / diawali # diabaikan. Nama panjang diproses lebih dulu."""
    if not path.exists():
        return []
    nama = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines()]
    nama = [n for n in nama if n and not n.startswith("#")]
    return sorted(set(nama), key=len, reverse=True)


def _ganti_sapaan(match: re.Match) -> str:
    sapaan, kata_nama = match.group(1), match.group(2)
    if kata_nama.split()[0].lower().strip(".") in JABATAN:
        return match.group(0)                         # "Pak Ketua" -> biarkan
    return f"{sapaan} [NAMA]"


_SAPAAN1 = r"(?:" + "|".join(SAPAAN) + r")\b\.?"
# sapaan boleh berurutan: "Bapak Haji Contoh", "Bapak Dr. Contoh"
_POLA_SAPAAN = re.compile(
    r"\b(" + _SAPAAN1 + r"(?:\s+" + _SAPAAN1 + r")*)\s+(" + _KATA_KAPITAL + r"(?:\s+" + _KATA_KAPITAL + r"){0,3})")
# Nama urutan kelahiran Bali tanpa "I"/"Ni" ("Made Contoh") dan ejaan Whisper yang menempel/meleset
# ("Iwayen Contoh", "Inyoman Contoh", "I Ketutro Contoh"). Tanpa awalan, nama depan harus berhuruf kapital.
_INTI_BALI = r"(?:Made|Way[ae]n|Nyoman|Ketut|Putu|Kadek|Komang|Gede|Gusti|Dewa)"
_POLA_BALI = re.compile(
    r"\b(?:(?:" + "|".join(NAMA_DEPAN_BALI) + r")"
    r"|(?:I\s?(?i:" + _INTI_BALI[3:-1] + r")|Ni\s+" + _INTI_BALI + r")[a-z]*|" + _INTI_BALI + r"\b)"
    r"(?:\s+" + _KATA_KAPITAL + r"){1,3}")


def anonymize(text: str, names: list[str] | None = None) -> tuple[str, Counter]:
    """Ganti data pribadi dengan token. Return (teks_anonim, hitungan per jenis token)."""
    hit = Counter()

    def sub(pola, pengganti, t, jenis):
        t2, n = pola.subn(pengganti, t)
        hit[jenis] += n
        return t2

    t = sub(POLA_EMAIL, "[EMAIL]", text, "EMAIL")
    t = sub(POLA_NIK, "[NIK]", t, "NIK")
    t = sub(POLA_HP, "[NOHP]", t, "NOHP")
    for nama in names or []:                          # daftar nama manual (paling dapat dipercaya)
        t = sub(re.compile(r"\b" + re.escape(nama) + r"\b", flags=re.I), "[NAMA]", t, "NAMA")
    t = sub(_POLA_BALI, "[NAMA]", t, "NAMA")
    t2 = _POLA_SAPAAN.sub(_ganti_sapaan, t)
    hit["NAMA"] += t2.count("[NAMA]") - t.count("[NAMA]")
    t = re.sub(r"(\[NAMA\])(\s+\[NAMA\])+", r"\1", t2)   # "[NAMA] [NAMA]" -> "[NAMA]"
    return t, hit


def candidate_names(texts: list[str], names: list[str] | None = None) -> Counter:
    """Calon nama orang (pola sapaan/nama Bali) yang BELUM ada di daftar_nama.txt.
    Membantu mengisi daftar nama: periksa hasilnya, salin yang memang nama orang."""
    sudah = {n.lower() for n in names or []}
    calon = Counter()
    for t in texts:
        for m in _POLA_SAPAAN.finditer(t):
            nama = m.group(2)
            if nama.split()[0].lower().strip(".") not in JABATAN and nama.lower() not in sudah:
                calon[nama] += 1
        for m in _POLA_BALI.finditer(t):
            if m.group(0).lower() not in sudah:
                calon[m.group(0)] += 1
    return calon
