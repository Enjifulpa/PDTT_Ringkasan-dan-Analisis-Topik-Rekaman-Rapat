"""Stopword lisan dan frasa sopan bahasa Indonesia: partikel wacana, kata tunjuk, sapaan, formula sopan khas rapat.

Kenapa dipisah dari stopword biasa (Sastrawi + STOPWORD_RAPAT di src/preprocess.py)?
  Kata-kata ini menandai GAYA BICARA, bukan isi rapat. Rapat yang diskusinya spontan (mikrofon kamera) memuat jauh
  lebih banyak "itu, ya, kan" daripada rapat yang pesertanya membacakan laporan. Kalau dibiarkan, model klasifikasi
  memakai gaya bicara sebagai penanda kategori (mis. "itu, ya, kan" -> tata_ruang), bukan kata topiknya.

Dipakai untuk : fitur klasifikasi (semua varian preprocessing, termasuk "minimal"), topic modeling, kata kunci.
                ringkasan TextRank-TFIDF (hanya untuk MENGHITUNG kemiripan & menyaring kalimat; kalimat yang keluar asli).
TIDAK dipakai : sentence embedding, yang membaca kalimat utuh.

Daftar berisi bentuk asli DAN bentuk setelah normalisasi ("gini" -> "begini"), karena varian "minimal" tidak
melewati kamus normalisasi. Pencocokan per kata utuh dan SEBELUM stemming.

"izin" SENGAJA tidak ada di daftar kata, karena di rapat tata ruang izin adalah topik ("dibangun tanpa izin"). Yang
dibuang adalah FRASA sopannya ("mohon izin", "izin menyampaikan", "izin pak") lewat hapus_frasa_sopan().
"""
from __future__ import annotations

import re

STOPWORD_LISAN: dict[str, set[str]] = {
    # penekan/penghubung ucapan, tidak punya arti sendiri
    "partikel wacana": {
        "ya", "yah", "iya", "kan", "nah", "nih", "tuh", "sih", "dong", "deh", "lah", "kok", "toh", "pun", "loh", "lho",
        "nya",                                   # "-nya" yang ditulis terpisah oleh Whisper
    },
    # bunyi ragu/pengisi jeda
    "bunyi pengisi": {"eh", "ehm", "ee", "eee", "eeh", "em", "emm", "hm", "hmm", "oh", "anu"},
    # menunjuk konteks ruangan/ucapan, bukan topik
    "kata tunjuk": {
        "itu", "ini", "gitu", "gini", "begitu", "begini", "itulah", "inilah", "begitulah", "situ", "sini", "tadi",
    },
    # perangkai kalimat lisan
    "perangkai lisan": {
        "jadi", "terus", "trus", "apa", "apanya", "namanya", "istilahnya", "maksudnya", "kayak", "kayaknya", "gimana",
    },
    # ragam santai; padanan bakunya sudah ada di daftar Sastrawi
    "ragam santai": {
        "aja", "kalo", "nggak", "ngga", "gak", "ga", "enggak", "engga", "ndak", "udah", "emang", "cuman",
    },
    # sapaan dan kata ganti orang
    "sapaan & kata ganti": {
        "pak", "bapak", "ibu", "bu", "saudara", "saudari", "mbak", "teman", "saya", "aku", "kami", "kita", "anda",
        "kamu", "beliau",
    },
    # formula sopan pembuka/penutup giliran bicara
    "formula sopan": {
        "terima", "kasih", "makasih", "baik", "oke", "ok", "okay", "mohon", "maaf", "silakan", "silahkan",
        "nggih", "assalamu", "assalamualaikum", "alaikum", "waalaikumsalam", "hormati", "terhormat",
    },
}

# gabungan semua kelompok, inilah yang dipakai preprocessing
SEMUA_STOPWORD_LISAN: frozenset[str] = frozenset().union(*STOPWORD_LISAN.values())

# salam pembuka/penutup: hanya dipakai porsi_basa_basi (di klasifikasi sudah ada di STOPWORD_RAPAT)
KATA_SALAM = frozenset({
    "om", "swastiastu", "santi", "shanti", "salam", "sejahtera", "rahayu", "selamat", "pagi", "siang", "sore", "malam",
    "warahmatullahi", "wabarakatuh", "wr", "wb", "hadirin", "sekalian", "pimpinan",
})

# ---------------------------------------------------------------- frasa sopan dengan "izin"
_IZIN = r"(?:izin|ijin|idzin|idjin)"
_J = r"[\s,]+"                                                    # jeda: spasi/koma, TIDAK melewati akhir kalimat
_SAPAAN = r"(?:pak|bapak|bu|ibu)"
_PEJABAT = r"(?:pimpinan|ketua|moderator|majelis|hadirin)"
_PRONOMINA = r"(?:saya|kami|kita|aku)"
_KERJA = (r"(?:bertanya|tanya|nanya|menanyakan|menyampaikan|sampaikan|nyampaikan|menanggapi|tanggapi|menambahkan|"
          r"tambahkan|menambah|menjelaskan|jelaskan|melaporkan|laporkan|lapor|melapor|menjawab|jawab|memaparkan|"
          r"paparkan|melanjutkan|lanjutkan|lanjut|berbicara|bicara|interupsi|menyela|menampilkan|tampilkan|"
          r"mengingatkan|mengusulkan|memperkenalkan|meninggalkan|bergabung|share)")
_AKHIR = rf"(?:{_J}(?:{_SAPAAN}|{_PEJABAT})\b)*"                   # "... pak ketua"
_TINDAKAN = rf"(?:{_J}{_PRONOMINA})?(?:{_J}untuk)?{_J}{_KERJA}\b"
# izin sebagai OBJEK (dokumen/persetujuan): frasa tidak dibuang
_OBJEK = (r"(?:lokasi|lingkungan|mendirikan|bangunan|membangun|pembangunan|usaha|prinsip|operasional|operasi|tambang|"
          r"pertambangan|reklamasi|pemanfaatan|tinggal|praktik|edar|gedung|keramaian|tata|ruang|lahan)")
_SEBELUM_BERMAKNA = {
    "tanpa", "ada", "punya", "mempunyai", "memiliki", "miliki", "belum", "tidak", "nggak", "surat", "dapat", "mendapat",
    "mendapatkan", "mengantongi", "urus", "mengurus", "pengurusan", "proses", "cabut", "dicabut", "mencabut", "pencabutan",
    "sesuai", "terkait", "soal", "masalah", "pemberian", "memberi", "memberikan", "diberikan", "keluar", "keluarkan",
    "mengeluarkan", "dikeluarkan", "terbit", "menerbitkan", "diterbitkan", "penerbitan", "pemegang", "dokumen", "status",
    "semua", "seluruh", "syarat", "pelanggaran", "melanggar",
}
# "Izin." sebagai satu kalimat utuh = sapaan sebelum bicara. Setelah tanda tanya dibiarkan, karena bisa berupa
# jawaban ("Apa yang belum ada? Izin.").
_IZIN_SENDIRI = re.compile(rf"(?:^|(?<=[.!]))\s*{_IZIN}(?:{_J}{_IZIN})*\s*(?:[.!]+|$)", flags=re.I)
_FRASA_SOPAN = re.compile("|".join([
    rf"\bmohon(?:{_J}maaf)?{_J}{_IZIN}\b(?!{_J}{_OBJEK}\b)(?:{_TINDAKAN})?{_AKHIR}",     # mohon izin (menyampaikan) ...
    rf"\b{_IZIN}{_TINDAKAN}{_AKHIR}",                                                      # izin (saya) bertanya
    rf"\b{_IZIN}{_J}(?:{_SAPAAN}|{_PEJABAT})\b{_AKHIR}",                                   # izin pimpinan / izin pak
    rf"\b(?:izinkan|ijinkan)(?:{_J}juga)?{_J}(?:{_PRONOMINA}|{_SAPAAN}|{_PEJABAT})\b(?:{_TINDAKAN})?{_AKHIR}",  # izinkan saya
]), flags=re.I)


def hapus_frasa_sopan(text: str) -> str:
    """Buang frasa sopan ber-"izin", SEBELUM tokenisasi dan sebelum tanda baca dihapus (supaya "tanpa izin. Pak Ketua"
    tidak terbaca "izin pak"). Frasa dibiarkan kalau kata sebelumnya menunjukkan izin sebagai topik:
    "dibangun tanpa izin, Pak" tetap utuh, sedangkan "Izin Pak, saya mau bertanya" dibuang. Kalimat yang isinya hanya "Izin."/"Ijin." juga dibuang."""
    def ganti(m: re.Match) -> str:
        sebelum = re.search(r"([A-Za-z]+)\s+$", text[:m.start()])
        if sebelum and sebelum.group(1).lower() in _SEBELUM_BERMAKNA:
            return m.group(0)
        return " "
    return _FRASA_SOPAN.sub(ganti, _IZIN_SENDIRI.sub(" ", text))


def porsi_basa_basi(text: str) -> float:
    """Porsi kata lisan/salam/frasa sopan di sebuah kalimat (0-1). Angka dihitung sebagai isi."""
    kata = re.findall(r"[a-z0-9]+", text.lower())
    isi = [w for w in re.findall(r"[a-z0-9]+", hapus_frasa_sopan(text.lower()))
           if w not in SEMUA_STOPWORD_LISAN and w not in KATA_SALAM]
    return 1 - len(isi) / len(kata) if kata else 1.0


def hapus_stopword_lisan(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in SEMUA_STOPWORD_LISAN]


def adalah_lisan(term: str) -> bool:
    """True kalau term (unigram/bigram) memuat minimal satu stopword lisan."""
    return any(w in SEMUA_STOPWORD_LISAN for w in term.split())


def tabel_stopword_lisan():
    """Daftar per kelompok sebagai tabel, untuk notebook dan laporan."""
    import pandas as pd
    return pd.DataFrame([{"kelompok": k, "jumlah": len(v), "kata": ", ".join(sorted(v))}
                         for k, v in STOPWORD_LISAN.items()])
