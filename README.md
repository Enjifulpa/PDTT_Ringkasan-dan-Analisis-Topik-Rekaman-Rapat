# PDTT Kasus 7 — Ringkasan & Analisis Topik Rekaman Rapat (Audio → Teks)

**Kelompok 13 · Kelas VA233**
- I Komang Ngurah Aditya Putra (230030288)
- I Gusti Bagus Kusuma Adi Putra (230030597)

**Dosen pengampu:** Ir. Putu Adi Guna Permana, S.Kom., M.Kom., IPM, ASEAN Eng.

Repositori: https://github.com/Enjifulpa/PDTT_Ringkasan-dan-Analisis-Topik-Rekaman-Rapat

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Enjifulpa/PDTT_Ringkasan-dan-Analisis-Topik-Rekaman-Rapat/blob/main/notebooks/PDTT_Kasus7_Notulen_Rapat.ipynb)
(Data dan hasil tidak ada di repo. Supaya *Run all* di Colab berhasil, folder **PDTT_Kasus7** tetap harus ada di
Google Drive; lihat *Menjalankan di Google Colab*.)

Tugas Proyek M2, mata kuliah Pengolahan Data Tak Terstruktur, ITB STIKOM Bali.
Notebook utama: `notebooks/PDTT_Kasus7_Notulen_Rapat.ipynb`.

## Prasyarat

- Python 3.13 (diuji di 3.13.14 Windows 11, CPU-only). Colab (Python 3.12) juga didukung.
- **ffmpeg** di PATH. Windows: `winget install --id Gyan.FFmpeg -e`, lalu buka ulang terminal / VS Code.
- Untuk mengunduh dari YouTube, yt-dlp butuh runtime JavaScript: **Deno** atau **Node.js** (salah satu cukup).

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name pdtt-kasus7 --display-name "PDTT Kasus7 (.venv)"
python -m nbstripout --install
```

macOS/Linux: aktifkan dengan `source .venv/bin/activate`. `requirements-lock.txt` berisi versi semua paket
(termasuk dependensi turunan) untuk Windows/Python 3.13. Jangan dipakai di Colab.

## Alur kerja

1. Isi `data/raw/sources.csv` (lihat petunjuk di bawah).
2. Unduh audio: `python src/download_audio.py` (dari root proyek, venv aktif).
3. Isi kolom `sumber_rekaman` di `data/raw/metadata.csv` (`feed_langsung` / `zoom` / `mic_kamera`, hasil dengar).
4. Buka notebook di VS Code, pilih kernel **PDTT Kasus7 (.venv)**, lalu *Run All*. Bagian C membuat varian audio
   a/b/c (+ d untuk `mic_kamera`); bagian D membuat template transkrip referensi. `SAMPLE_MODE = True` di sel
   konfigurasi berarti hanya 2 rekaman yang diproses (uji cepat).
5. **Perkiraan lama transkripsi:** selama `WHISPER_MODEL_DATASET = None`, sel D.4a mentranskripsi satu klip uji
   3 menit dengan `base` dan `small`, lalu mencetak perkiraan lama transkripsi penuh dan jam selesainya.
6. Isi transkrip referensi (nomor 3 di bawah) lalu jalankan lagi sampai D.2: WER Whisper `base`/`small` × varian
   audio, per sumber rekaman, beserta usulan varian. Isi `WHISPER_VARIAN_FULL`, `WHISPER_MODEL_DATASET` (transkripsi semua rapat,
   bawaan `large-v3`), dan `WHISPER_MODEL_INFERENSI` (aplikasi, bawaan `small`) (CHECKPOINT 2), ubah
   `IZINKAN_TRANSKRIPSI_BARU = True`, lalu *Run All*. `large-v3` di CPU butuh beberapa jam. Selama transkripsi,
   laptop harus tersambung charger dan mode sleep dimatikan.
   Kalau terhenti, jalankan ulang: file yang selesai diambil dari cache.
   Bagian yang gagal ditranskripsi diperbaiki dengan `python src/tambal_transkrip.py` (daftarnya ada di skrip itu).
7. Isi data manual lainnya (bagian berikutnya), lalu *Run All* lagi. Langkah lambat di-cache, jadi tidak diulang.

Setiap bagian notebook yang datanya belum ada akan **dilewati dengan pesan**, bukan error. Tabel
"Status data manual" di awal dan akhir notebook menunjukkan apa yang masih kurang.

Dari terminal: `jupyter nbconvert --to notebook --execute --inplace notebooks/PDTT_Kasus7_Notulen_Rapat.ipynb`

Untuk Google Colab, lihat [Menjalankan di Google Colab](#menjalankan-di-google-colab).

## Menjalankan di Google Colab

> **Petunjuk untuk dosen**
> 1. Buka link folder **PDTT_Kasus7** yang kami bagikan → klik kanan folder → *Atur* → *Tambahkan pintasan*
>    (*Organize → Add shortcut*) → **My Drive**.
> 2. Buka `PDTT_Kasus7/notebooks/PDTT_Kasus7_Notulen_Rapat.ipynb` → *Buka dengan* → *Google Colaboratory*.
> 3. *Runtime* → *Run all* → izinkan akses Google Drive.
>
> Tidak ada yang perlu diubah: notebook menemukan folder proyek sendiri dan memasang paket yang belum ada.
> Kalau folder tidak ditemukan, notebook berhenti dengan pesan *"Tambahkan pintasan folder PDTT_Kasus7 ke
> My Drive"*. Audio dan transkrip asli tidak dibagikan (memuat nama asli), jadi Bagian B–D menampilkan hasil
> tersimpan; Bagian E–L dihitung ulang dari transkrip yang sudah dianonimkan.

Di Colab notebook berjalan **tanpa audio dan tanpa nama asli**, dengan bahan dari folder `outputs/untuk_drive/`.
Cukup *Run all*, tanpa perlu mengubah apa pun selain lokasi folder.

| Bagian | Di Colab |
|---|---|
| B–D (audio, Whisper, WER, cek mutu) | **tidak dihitung ulang**: tabel dan grafik tersimpan ditampilkan dengan tanda `[HASIL TERSIMPAN]` |
| E (anonimisasi) | memuat `data/processed/transkrip_anonim/*.json` (sudah dianonimkan di laptop) |
| F–L (preprocessing, fitur, model, ringkasan, topik, ekspor) | dihitung ulang seperti di laptop |

**1. Siapkan bahan (di laptop).** Jalankan notebook lokal sekali (*Run All*) supaya transkrip teranonim dan
tabel hasil terbaru, lalu:

```powershell
python scripts/siapkan_untuk_drive.py
```

Skrip menyusun `outputs/untuk_drive/PDTT_Kasus7/`, lalu memindai semua berkasnya dari nama di
`daftar_nama.txt`. Unggah hanya kalau hasilnya `"temuan": {}` dan `"berkas_terlarang": []`. Isinya: `src/`,
`requirements.txt`, notebook tanpa output, `data/raw/{sources,metadata}.csv`, `data/processed/` (transkrip
teranonim, `segmen.csv`, cache embedding), `data/labels/label_segmen.csv`, `models/`, serta tabel/gambar Bagian B–E
dan hasil ROUGE (J.2). Yang tidak ikut: audio, transkrip Whisper mentah, seluruh `data/reference/` (ringkasan acuan,
transkrip referensi WER, `daftar_nama.txt`, `kandidat_nama.txt`, draf), dan `.env`. Di Colab, ROUGE ditampilkan dari
hasil tersimpan. Folder ini tidak di-commit.

**2. Unggah ke Google Drive.** Buka drive.google.com → *My Drive* → seret folder `PDTT_Kasus7` (dari
`outputs/untuk_drive/`) ke sana, sehingga terbentuk `My Drive/PDTT_Kasus7/src`, `.../notebooks`, dan seterusnya.
Bagikan folder hanya ke anggota kelompok dan dosen (akses *Lihat* cukup), bukan "siapa saja yang punya link".

**3. Buka dan jalankan.** Di Drive, klik kanan `PDTT_Kasus7/notebooks/PDTT_Kasus7_Notulen_Rapat.ipynb` →
*Open with* → *Google Colaboratory*.
- Folder proyek dicari otomatis: semua folder bernama `PDTT_Kasus7…` yang berisi `src/` dan `requirements.txt`
  di My Drive sampai 3 tingkat, termasuk pintasan (*shortcut*) dan Shared drives. Kalau tidak ketemu, dipakai
  `PROJECT_ROOT_BAWAAN` (`/content/drive/MyDrive/PDTT_Kasus7`). Kalau itu juga tidak ada, notebook berhenti dengan
  pesan "Tambahkan pintasan folder PDTT_Kasus7 ke My Drive". Isi `PROJECT_ROOT` di sel kode pertama hanya kalau
  pencarian memilih folder yang salah.
- Kalau folder Drive hanya bisa dibaca (akses *Lihat*), notebook menyalinnya (±11 MB) ke `/content/PDTT_Kasus7_kerja`
  dan bekerja di sana. Hasilnya hilang saat sesi Colab berakhir.
- *Runtime* → *Run all* → izinkan akses Google Drive saat diminta. Runtime CPU sudah cukup.
- Sel deteksi lingkungan memasang paket yang belum ada di Colab, tanpa pin versi. Paket audio (faster-whisper
  dll.) tidak dipasang, kecuali `PASANG_PAKET_AUDIO = True`.
- Jalan pertama juga mengunduh model embedding dan memakan waktu lebih lama.

Hasil (tabel, grafik, notulen, `outputs/mongo_export/`, `models/`) ditulis ke folder Drive yang sama (kalau bisa ditulisi). Mengubah lalu
menyimpan model di Colab tidak memengaruhi laptop; salin balik secara manual kalau memang dibutuhkan. Kalau
data di laptop berubah (label, transkrip, ringkasan acuan), jalankan ulang langkah 1 dan unggah ulang.

## Data yang diisi manual

Urutan pengisian disusun supaya kerjanya sedikit. Semua file bisa diedit di VS Code atau Excel.

### 1. `data/raw/sources.csv` — daftar video (14 dipakai, ditambah R01 yang dikecualikan dan R18 cadangan)

| kolom | isi | contoh |
|---|---|---|
| `id_rapat` | kode unik, huruf/angka/`_`/`-` saja | `R01`, `R02`, … |
| `judul` | judul rapat (boleh disingkat) | `Rapat Kerja Komisi IV dengan Dinas Pendidikan` |
| `channel` | nama kanal YouTube / lembaga | `DPRD Provinsi Bali` |
| `url` | tautan video | `https://www.youtube.com/watch?v=...` |
| `tanggal_rapat` | format `YYYY-MM-DD`; kosongkan bila tidak tahu (diisi tanggal unggah) | `2025-03-17` |
| `mulai` | posisi awal potongan di video, `hh:mm:ss`; **kosongkan untuk pemilihan otomatis** | `00:12:30` |
| `selesai` | posisi akhir potongan, `hh:mm:ss`; kosongkan untuk otomatis | `00:32:30` |
| `catatan` | **kategori video** di bagian pertama, boleh diikuti info lain setelah `\|` | `lainnya \| Bali \| asal topik: sosial` |

- Baris yang `id_rapat`-nya diawali `CONTOH` diabaikan. Boleh dihapus atau dibiarkan.
- **Video cadangan:** awali `catatan` dengan `cadangan |` (mis. `cadangan | tata_ruang | Bali`). Barisnya tidak diunduh dan
  tidak dipakai. Untuk memakainya, hapus kata `cadangan |`.
- **Potongan:** kalau `mulai` dan `selesai` diisi, keduanya dipakai (`metode_potong = manual`; hanya `mulai` →
  `selesai` = `mulai` + 20 menit). Kalau keduanya kosong, potongan dipilih otomatis (`metode_potong = otomatis`):
  1. audio utuh diunduh (audio saja, bitrate rendah);
  2. awal bicara berkelanjutan dideteksi dengan VAD Silero: detik pertama yang 60 detik berikutnya berisi ≥ 60%
     ucapan, sehingga layar tunggu, musik, dan hening terlewati (dipindai sampai 90 menit pertama);
  3. `mulai` = awal bicara + 10 menit (melewati doa/sambutan), `selesai` = `mulai` + 20 menit. Video yang terlalu
     pendek digeser mundur supaya tetap 20 menit dan tidak melewati akhir video.
- Hasilnya dicatat di `metadata.csv` (`mulai`, `selesai`, `metode_potong`, `awal_bicara`, `durasi_video`). Klip
  pratinjau 15 detik dari awal tiap potongan ada di `data/interim/preview/<id_rapat>.wav` untuk dicek cepat.
  Audio utuh dihapus setelah dipotong; yang disimpan hanya WAV 16 kHz mono potongannya.
- Rencana: **14 video × 20 menit** (±4,7 jam). Dengan unit analisis ±30 detik, hasilnya ±430–460 sampel teks
  (syarat ≥ 300).
- **Header harus persis** `id_rapat,judul,channel,url,tanggal_rapat,mulai,selesai,catatan`. Kalau kolomnya
  berbeda, notebook dan `download_audio.py` menolak file itu dan menyebutkan kolom yang tidak ada.
- **Skema 6 kategori:** `tata_ruang`, `infrastruktur`, `pendidikan`, `kesehatan`, `anggaran` (masing-masing
  2 rapat) dan `lainnya` (3 rapat: sosial, pariwisata, lingkungan).
- **Kategori video = bagian pertama `catatan` sebelum `|`**, dinormalisasi: huruf kecil, bagian sebelum `/`,
  spasi = `_` (`Infrastruktur/transportasi` → `infrastruktur`, `Tata ruang` → `tata_ruang`). Bagian sesudah `|`
  (mis. `asal topik: sosial`) hanya informasi, **bukan label**. Kategori ini menjadi saran label default untuk
  semua segmen video itu (lihat nomor 5). Tabel `B_topik_video` di notebook menunjukkan kategori yang terbaca dan
  memberi peringatan bila bagian pertama tidak dikenali.
- Kalau mengedit di Excel, simpan tetap sebagai **CSV**. Format jam yang diubah Excel (mis. `0:12:30`) tetap terbaca.

Skrip melewati WAV yang sudah ada. Satu video gagal tidak menghentikan video lain, dan daftar video yang gagal
dicetak di akhir. Opsi lain: `--only R03 R05` (ulang video tertentu), `--force` (proses ulang; mengunduh ulang
karena audio utuh sudah dihapus), `--keep-download` (simpan audio utuh),
`--cookies-from-browser chrome` (kalau YouTube meminta login).

### 2. `data/reference/daftar_nama.txt` — nama untuk anonimisasi

Satu nama per baris. Setelah transkripsi, notebook menyimpan calon nama yang ditemukan otomatis ke
`data/interim/kandidat_nama.csv`. Salin yang memang nama orang (termasuk variasi panggilan, mis. `Sudarta`),
lalu jalankan ulang. Jabatan ("Ketua", "Kadis") tidak perlu dimasukkan.

### 3. `data/reference/transkrip_<id>.txt` — transkrip manual untuk WER (4 rekaman × ±90 detik)

Template dibuat otomatis (Bagian D.1) untuk R05 & R17 (`mic_kamera`), R10 (`zoom`), dan R07 (`feed_langsung`)
(R01 dikecualikan karena berupa paket berita, `transkrip_R01.txt` tidak perlu diisi),
diatur lewat `REFERENSI_RAPAT` di sel konfigurasi. Rentangnya dipilih otomatis: bagian ±90 detik yang **paling padat
ucapan** (VAD), dengan batas di jeda. Baris `# mulai:`/`# selesai:` = posisi di file `data/raw/audio/<id>.wav`
(posisi di video YouTube juga dicantumkan). Klip dengar dengan rentang persis sudah disiapkan di
`data/interim/referensi_dengar/transkrip_<id>.wav`. Ketik **semua** kata yang diucapkan di bawah baris `#`.
Angka ditulis sebagai angka. Kalau rentang diubah, ubah juga baris `mulai`/`selesai`.

**Post-editing.** Supaya tidak mengetik dari nol, `python src/draf_referensi.py` membuat draf dengan model Whisper yang
berbeda dari yang dievaluasi (bukan `base`/`small`):
1. buka `data/reference/draf/draf_<id>.txt` (satu segmen per baris, diawali `[mm:ss]`) dan dengarkan klipnya;
2. koreksi semua kesalahan, termasuk ucapan yang **tidak ada** di draf. Kata bahasa Bali (mis. *napi* = apa) ditulis sesuai
   yang terdengar. Ucapan yang benar-benar tidak bisa dipastikan ditulis `[tidak jelas]`, dan bagian itu tidak dihitung di WER;
3. salin hasilnya ke `transkrip_<id>.txt` di bawah baris `#`, tanpa timestamp;
4. setelah **semua** klip selesai, ubah `REFERENSI_DIKONFIRMASI = True` di sel konfigurasi supaya D.2 berjalan.

Draf yang sudah ada tidak ditimpa skrip. Draf mentah di `data/transcripts/draf_referensi/` jangan diedit, karena dipakai D.2
untuk menghitung banyaknya koreksi.

### 4. `data/reference/ringkasan_<id>.txt` — ringkasan acuan untuk ROUGE (3–5 rapat)

Template dibuat otomatis untuk 5 rapat pertama. Isi 5–10 poin pokok bahasan, keputusan, dan tindak lanjut
(±100–200 kata), satu poin per baris. Jangan menyalin dari ringkasan otomatis. Baris yang diawali `#` diabaikan.
Yang dipakai sekarang: R02, R07, R09, berupa **ringkasan acuan (draf dibantu AI, diperiksa penulis)**: drafnya dibuat
dengan bantuan AI (Claude) dari transkrip, lalu diperiksa penulis. Karena bukan tulisan manusia murni, skor ROUGE perlu
dibaca hati-hati (lihat Keterbatasan di notebook).

### 5. `data/labels/label_segmen.csv` — label kategori segmen (≥ 60, idealnya semua)

Dibuat otomatis di Bagian I. Isi kolom **`label`** dengan membaca `teks`. `saran_label` hanya membantu:
- default = kategori video dari `catatan` (`sumber_saran = topik_video`);
- segmen yang topik LDA-nya jelas mengarah ke kategori lain sudah dikoreksi (`sumber_saran = koreksi_lda (...)`).
  Syaratnya: bobot topik ≥ 0,5 (untuk video `lainnya` ≥ 0,8) dan topik itu khas kategori tujuan, bukan topik
  yang dimiliki bersama kategori asal;
- video tanpa topik di `catatan` memakai tebakan kata kunci (`sumber_saran = kata_kunci`).

Kolom `perlu_cek` terisi untuk potongan R19 yang menyebut irigasi, jembatan, saluran, atau sungai (kata yang ditemukan
ditulis di dalam kurung siku). Filter kolom ini di Excel, lalu putuskan `tata_ruang` atau `infrastruktur`.

Kalau saran sudah benar, salin ke `label`; kalau salah, ketik kategori yang benar. Prioritaskan memeriksa
baris `koreksi_lda`, baris yang `saran_kata_kunci`-nya berbeda dari `saran_label`, dan segmen pembuka/penutup
rapat. Kategori: `tata_ruang`, `infrastruktur`, `pendidikan`, `kesehatan`, `anggaran`, `lainnya`. Kata kunci
kelima kategori pertama ada di `KATEGORI_SEED` (`src/classify.py`). `lainnya` adalah kategori sisa tanpa kata
kunci: untuk segmen yang tidak masuk kelima kategori (termasuk doa, sambutan, urusan teknis rapat). Saat training,
kategori dengan kurang dari 5 segmen digabung ke `lainnya`. Hanya kolom `label` yang dipakai untuk training. Label
**`buang`** (basa-basi, perkenalan, tata tertib) tidak dipakai untuk pelatihan dan evaluasi, tetapi segmennya tetap ada
di dataset dan ringkasan. Kolom `sumber_label` mencatat asal label (`otomatis` atau `usulan_claude`). Isian `label`,
`perlu_cek`, `alasan_cek`, `sumber_label`, dan urutan baris tetap aman walau file dibuat ulang.

**Evaluasi.** Bagian I menilai setiap model dengan dua cara, lalu menampilkannya berdampingan
(`outputs/tables/I_split_acak_vs_lomo.csv`):
- **split acak** 80:20 stratified: segmen dari rapat yang sama bisa ada di data latih dan uji, jadi hasilnya cenderung optimis;
- **leave-one-meeting-out (LOMO)**: setiap rapat bergiliran disisihkan utuh, lalu model dilatih dari semua rapat
  sisanya. Ini lebih dekat ke pemakaian nyata (rapat baru) dan cenderung pesimis, karena tiap kategori hanya
  punya 2–3 rapat sehingga saat satu disisihkan model hanya belajar dari 1–2 rapat sejenis.

Semua model memakai bobot kelas seimbang (`class_weight="balanced"` atau setara) karena jumlah rapat per kategori berbeda.

Selisih keduanya dibahas di analisis kesalahan (I.6), bersama akurasi per rapat dan kata paling berpengaruh tiap kelas.
I.7 membandingkan tiga versi: semua label, hanya label `usulan_claude`, dan LOMO dengan R17 + R19 (rapat kembar)
disisihkan bersamaan. **Model aplikasi dipilih berdasarkan F1-macro versi ketiga** karena aplikasi dipakai untuk rapat
baru; skor split acak terlalu optimis.

### 6. `data/raw/metadata.csv` — periksa saja

Diisi otomatis oleh `download_audio.py` (judul, tanggal, channel, potongan, durasi, lisensi). Periksa kolom
`tanggal` dan `instansi_unit`, lalu isi **`sumber_rekaman`** dari hasil dengar:
`feed_langsung` (siaran resmi/ulang feed), `zoom` (rekaman Zoom, terkompresi), atau `mic_kamera` (kamera di ruang
rapat: gema, noise ruangan). Kolom ini menentukan varian audio d dan tabel WER per sumber. Editan manual di kolom
deskriptif (termasuk `sumber_rekaman`) tidak akan ditimpa saat skrip dijalankan ulang.

Untuk tidak memakai satu rapat, isi `dikecualikan` = `ya` dan tulis `alasan_dikecualikan`. Audio dan transkripnya tetap
tersimpan, tetapi notebook melewatinya. Video pengganti sebaiknya memakai `id_rapat` **baru** (mis. `R17`), supaya
metadata lama tidak tercampur.

## Struktur folder

| Folder | Isi | Di-commit? |
|---|---|---|
| `data/raw/` | `sources.csv`, `metadata.csv` | ya |
| `data/raw/audio/` | WAV 16 kHz mono hasil unduhan | tidak (besar, hak cipta kanal) |
| `data/interim/` | pratinjau 15 detik, varian audio (`audio_prep/<varian>/`), klip referensi & WER, calon nama | tidak |
| `data/transcripts/` | hasil Whisper (.json per rekaman, segmen bertimestamp) | tidak (memuat nama asli) |
| `data/reference/` | transkrip referensi WER, ringkasan acuan ROUGE, daftar nama | tidak (memuat nama asli; tidak ikut ke Drive) |
| `data/labels/` | label kategori segmen | tidak (dibagikan lewat folder data) |
| `data/processed/` | dataset teks bersih, transkrip teranonim (`transkrip_anonim/`, bahan Colab), cache embedding | tidak |
| `src/` | modul Python (dipakai ulang API di tahap M3) | ya |
| `models/` | model & `pipeline_config.json` | tidak (besar) |
| `outputs/` | grafik, tabel, notulen, JSON untuk MongoDB | tidak (dibuat ulang oleh notebook) |
| `api/` | aplikasi tahap M3: FastAPI, MongoDB (impor, index, agregasi), uji, contoh JSON untuk tim web (`api/mock/`) | ya |
| `scripts/` | perintah singkat menyalakan/mematikan MongoDB, penyusun bahan Colab (`siapkan_untuk_drive.py`), reset database demo (`demo_reset.py`) | ya |
| `demo_start.bat`, `demo_reset.bat` | demo satu klik (MongoDB + API + browser) dan pengembalian database ke 14 rapat | ya |
| `web/` | halaman web (HTML/CSS/JS biasa) yang disajikan API di `/app/`; Chart.js disimpan lokal di `web/vendor/` | ya |
| `docs/` | kontrak API untuk tim web | ya |

## Cara berkontribusi

1. **Clone repo.**
   ```powershell
   git clone https://github.com/Enjifulpa/PDTT_Ringkasan-dan-Analisis-Topik-Rekaman-Rapat.git
   cd PDTT_Ringkasan-dan-Analisis-Topik-Rekaman-Rapat
   ```
2. **Siapkan `.venv`** dengan perintah di bagian *Setup*. Baris terakhirnya, `python -m nbstripout --install`, **wajib
   dijalankan sekali di setiap clone**. Tanpa itu output notebook bisa ikut ter-commit, padahal isinya bisa memuat nama asli.
   Cek dengan `python -m nbstripout --status`.
3. **Minta akses folder data** ke pemilik repo. Audio, transkrip, label, dan daftar nama tidak ada di GitHub. Salin isinya ke
   `data/` dengan susunan seperti tabel *Struktur folder*. Jangan bagikan folder itu ke luar kelompok.
4. **Buat branch per tugas** dari `main` terbaru, jangan commit langsung ke `main`.
   ```powershell
   git switch main
   git pull
   git switch -c label-segmen      # nama singkat sesuai tugas
   ```
5. **Commit atas nama sendiri.** Atur sekali per clone, dengan email yang terdaftar di akun GitHub masing-masing:
   ```powershell
   git config user.name "Nama Kamu"
   git config user.email "email-akun-github-kamu"
   ```
   Kalau email tidak ingin terlihat publik, pakai alamat `...@users.noreply.github.com` dari *GitHub > Settings > Emails*.
6. **Periksa sebelum commit** dengan `git status` dan `git diff --staged`: tidak boleh ada audio, transkrip, nama asli, atau
   kata sandi. Tulis pesan commit singkat dalam bahasa Indonesia, misalnya `Perbaiki saringan kalimat ringkasan`.
7. **Kirim branch dan buka pull request** ke `main`: `git push -u origin label-segmen`.

## Modul `src/`

| File | Isi |
|---|---|
| `download_audio.py` | unduh audio YouTube (yt-dlp) + potong (ffmpeg) + metadata |
| `audio_prep.py` | inventaris, varian preprocessing a/b/c/d (EBU R128, filter, kompresor, noisereduce), cek clipping, rentang padat ucapan (Bagian B–D) |
| `stt.py` | transkripsi faster-whisper + pengaman halusinasi, template referensi, WER/CER (Bagian D) |
| `draf_referensi.py` | draf transkrip referensi untuk post-editing manual (Bagian D) |
| `quality.py` | cek audio/teks berulang, loop halusinasi, narasi berita; pembersihan transkrip; potongan duplikat (Bagian D.5, F, I) |
| `anonymize.py` | anonimisasi nama/NIK/no. HP/email (Bagian E) |
| `preprocess.py` | preprocessing teks, kamus normalisasi & kata pengisi, segmentasi (Bagian F) |
| `stopword_lisan.py` | daftar stopword lisan per kelompok, frasa sopan ("mohon izin"), porsi basa-basi (Bagian F–J) |
| `features.py` | TF-IDF, sentence embedding, kata kunci TF-IDF/YAKE/KeyBERT (Bagian G) |
| `stopword_topik.py` | stopword domain rapat dan pengecualian stemming, khusus topic modeling (Bagian H) |
| `topics.py` | LDA + NMF (coherence c_v, k = 3–20), BERTopic dengan `nr_topics`; model topik aplikasi = c_v tertinggi (Bagian H) |
| `classify.py` | saran label, file label, model klasifikasi & metrik (Bagian I) |
| `indobert.py` | fine-tuning IndoBERT opsional (Bagian I) |
| `summarize.py` | lead-N, TextRank, ROUGE, format notulen (Bagian J) |
| `export_mongo.py` | dokumen MongoDB `meetings`, `segments`, `topik` (Bagian K) |
| `inference.py` | `NotulenPipeline`: audio → transkrip → kategori → topik (NMF) → kata kunci → notulen, untuk API tahap M3 |
| `utils.py` | seed, timer, simpan grafik/tabel, baca CSV, format waktu |

## Aplikasi (tahap M3): MongoDB

Kontrak API untuk tim web ada di `docs/kontrak_api.md`, contoh respons di `api/mock/`.

**Pasang sekali (Windows).** MongoDB Community Server dan alatnya dipasang dari paket resmi winget:

```powershell
winget install --id MongoDB.Server -e          # server + layanan Windows "MongoDB"
winget install --id MongoDB.Shell -e           # mongosh
winget install --id MongoDB.DatabaseTools -e   # mongoimport, mongodump, ...
winget install --id MongoDB.Compass.Full -e    # Compass (GUI, opsional)
Set-Service MongoDB -StartupType Manual        # PowerShell admin: tidak menyala otomatis saat laptop dinyalakan
```

Kalau layanan `MongoDB` tidak muncul (`Get-Service MongoDB`), jalankan ulang penginstal server dengan fitur layanan:
`msiexec /i mongodb-windows-x86_64-<versi>-signed.msi ADDLOCAL=ServerService SHOULD_INSTALL_COMPASS=0`.
Server hanya mendengarkan `127.0.0.1:27017`, jadi tidak bisa diakses dari laptop lain.

**Menyalakan dan mematikan** (dari folder proyek; jendela UAC muncul karena mengatur layanan Windows butuh hak admin):

```powershell
scripts\mongo-nyala     # Start-Service MongoDB
scripts\mongo-mati      # Stop-Service MongoDB
```

Nyalakan hanya saat mengerjakan aplikasi, dan matikan lagi setelah selesai supaya RAM tidak terpakai.

**Alamat database.** Salin `.env.example` menjadi `.env` (`copy .env.example .env`). Isinya
`MONGODB_URI=mongodb://localhost:27017/notulen` (nama database = `notulen`). `.env` tidak di-commit.

**Impor hasil notebook** (setelah Bagian K menulis `outputs/mongo_export/`):

```powershell
python -m api.impor_mongo          # tambahkan --kosongkan untuk menghapus koleksi dulu
python -m api.agregasi             # cek: ringkasan dashboard dan rekomendasi
python -m api.agregasi tanah       # cek: pencarian
```

Impor bisa dijalankan ulang: dokumen diganti per `_id`. Isi database:

| Koleksi | Isi | Index |
|---|---|---|
| `meetings` | satu dokumen per rapat: metadata, transkrip (sudah dianonimkan), notulen, kata kunci, topik dominan, sebaran dan kategori utama | text `cari_teks` (judul ×5, kata kunci ×3, ringkasan), `tanggal`, `kategori_utama` |
| `segments` | unit ±30 detik: teks, teks bersih, kategori prediksi, skor keyakinan, topik dominan | text `cari_teks` (teks, teks bersih), `id_rapat`+`start`, `topik` |
| `topik` | topik model aplikasi (NMF k=11): nama dan kata kunci. Rapat baru dari API memakai model yang sama (`models/topic_model.joblib`), jadi nomor topiknya cocok | – |

Ketiga koleksi punya validator `$jsonSchema` (field wajib dan tipenya). Text index memakai `default_language="none"`
karena MongoDB tidak punya stemmer bahasa Indonesia. Kata pencarian di-stem dengan preprocessing proyek lalu dicocokkan
ke `teks_bersih`, jadi "tanahnya" juga menemukan "tanah".

| File `api/` | Isi |
|---|---|
| `db.py` | koneksi (`MONGODB_URI` dari `.env`), validator skema, index |
| `impor_mongo.py` | impor `outputs/mongo_export/*.json` |
| `agregasi.py` | pipeline agregasi dashboard (`GET /statistik/topik`), pencarian (`GET /rapat`), detail dan status rapat |
| `main.py` | aplikasi FastAPI: 4 endpoint, CORS (dari `.env`), folder `web/` di `/app`, log satu baris per permintaan |
| `validasi.py` | middleware batas ukuran unggahan, cek tipe berkas (ekstensi, MIME, header, ffprobe), durasi ≤ 30 menit, isian form |
| `pekerja.py` | antrean pemrosesan di latar belakang (satu rapat per waktu), status dan tahap disimpan di MongoDB |
| `galat.py` | bentuk galat seragam `{"error": {status, kode, pesan, detail}}` |
| `tests/test_api.py` | uji semua endpoint dengan database terpisah `notulen_uji` dan pipeline palsu (±35 detik) |
| `tests/uji_alur.py` | uji alur lengkap dengan Whisper sungguhan: unggah → status → selesai → pencarian → dashboard |
| `mock/` | contoh respons untuk tim web, dibuat oleh `mock/buat_mock.py` |

## Aplikasi (tahap M3): API

Butuh: MongoDB menyala (`scripts\mongo-nyala`), data sudah diimpor, dan folder `models/` dari notebook
(`classifier.joblib`, `topic_model.joblib`, `pipeline_config.json`). Dari folder proyek, dengan venv aktif:

```powershell
python -m uvicorn api.main:app --port 8000 --no-access-log
```

Buka `http://localhost:8000/docs` untuk mencoba endpoint dari browser. Kontrak lengkap: `docs/kontrak_api.md`.

**Pengaturan di `.env`** (contoh lengkap di `.env.example`; ubah lalu jalankan ulang server):

| Variabel | Bawaan | Isi |
|---|---|---|
| `MONGODB_URI` | `mongodb://localhost:27017/notulen` | alamat dan nama database |
| `CORS_ORIGIN_REGEX` | `https?://(localhost\|127\.0\.0\.1)(:\d+)?` | origin yang boleh memanggil API dari browser: localhost/127.0.0.1 di port mana pun, jadi server pengembangan web (mis. `http://localhost:5173`) bisa langsung memanggil API. Kosongkan untuk mematikan CORS |
| `WEB_DIR` | `web` | folder web yang disajikan di `http://localhost:8000/app/` kalau foldernya ada (`index.html` jadi halaman awal). Kosongkan untuk mematikan |
| `PEMANASAN` | `1` | muat model (Whisper, classifier, model topik) saat server menyala, supaya unggahan pertama tidak menunggu model dimuat. Statusnya di `GET /kesiapan`. `0` = muat saat unggahan pertama |

**Demo dengan satu server:** folder `web/` (lihat [Menjalankan halaman web](#menjalankan-halaman-web)) disajikan
API; jalankan perintah uvicorn di atas lalu buka `http://localhost:8000/app/`. Karena web dan API ada di alamat yang sama, web cukup memanggil path relatif
(`/rapat`, `/statistik/topik`) tanpa CORS.

| Endpoint | Isi |
|---|---|
| `POST /rapat` | unggah audio (WAV/MP3/M4A/OGG/FLAC, ≤ 100 MB, ≤ 30 menit) + judul, tanggal, instansi, URL sumber → `202` + `id_rapat` |
| `GET /rapat/{id_rapat}` | status (`antre`/`diproses` + tahap dan progres/`gagal`) atau hasil lengkap kalau `selesai` |
| `GET /rapat?q=` | pencarian (text index) atau daftar rapat, dengan filter kategori/tanggal dan halaman |
| `GET /statistik/topik` | data dashboard: topik, kategori, tren tahunan, keyakinan, rekomendasi |
| `GET /kesiapan` | status pemanasan model (`berjalan` → `siap`) |

Unggahan diproses di latar belakang, satu per satu: praproses audio → transkripsi (Whisper `small`) → preprocessing
→ klasifikasi → topik → ringkasan → simpan. Dengan pemanasan (bawaan, ±5 detik saat server menyala), klip 2,5 menit
selesai dalam ±30 detik di laptop CPU, juga pada unggahan pertama. Audio yang diunggah
disimpan sementara di `data/uploads/` dan dihapus setelah diproses. Kalau server dimatikan saat ada rapat yang sedang
diproses, rapat itu ditandai `gagal` (`PROSES_TERPUTUS`) saat server menyala lagi.

**Ringkasan (notulen):** aplikasi memakai TextRank berbasis TF-IDF (`summary_method` di
`models/pipeline_config.json`), metode dengan ROUGE tertinggi di notebook Bagian J (ROUGE-1 0,227 vs 0,208 untuk
TextRank-embedding). Kalimat yang berakhir dengan kata sambung/preposisi (di, ke, dari, dan, yang, untuk, dengan, baik,
itu) dianggap terpotong dan tidak dipilih (`summary_buang_terpotong`). `textrank_embedding` dan `lead_n` tetap bisa
dipilih lewat `summary_method`. Notebook tetap memakai `METODE_NOTULEN` di sel konfigurasinya, dan 14 rapat hasil
notebook di database tetap berlabel `textrank_embedding`. Kalau Bagian K notebook dijalankan ulang, `pipeline_config.json`
ditulis ulang: setel lagi `summary_method` ke `textrank_tfidf`.

Log satu baris per permintaan tampil di terminal dan tersimpan di `outputs/logs/api.log`, mis.
`2026-12-22 23:35:38 INFO GET /statistik/topik 200 20ms`.

**Pengujian:**

```powershell
python -m pytest api/tests -q                                   # semua endpoint, ±35 detik, database notulen_uji
python -m api.tests.uji_alur data/demo/demo_R11_pendidikan.wav  # server harus jalan; Whisper sungguhan
```

Klip demo (`data/demo/`, tidak di-commit) diambil dari audio varian b rapat R11, detik 213–368 (2,6 menit, topik
pendidikan). Membuatnya ulang:
`ffmpeg -ss 213.3 -t 155 -i data/interim/audio_prep/b/R11.wav -c:a pcm_s16le data/demo/demo_R11_pendidikan.wav`.
`uji_alur.py` menghapus rapat uji dari database setelah selesai (`--simpan` untuk menyimpannya).

## Menjalankan halaman web

Halaman web ada di folder `web/`: HTML, CSS, dan JavaScript biasa tanpa framework dan tanpa langkah build.
Chart.js 4.6.4 disimpan lokal di `web/vendor/` (lisensi MIT), jadi demo tetap jalan tanpa internet.

**Demo satu klik:** klik dua kali **`demo_start.bat`** di folder proyek. Skrip ini menyalakan MongoDB kalau belum
jalan (jendela UAC muncul), menjalankan API di jendela "API Notulen", menunggu pemanasan model selesai, lalu membuka
`http://localhost:8000/app/`. Model dibaca dari cache (`HF_HUB_OFFLINE=1`), jadi tidak butuh internet. Setelah demo,
**`demo_reset.bat`** menghapus semua rapat hasil unggahan sehingga database kembali ke 14 rapat bawaan
(`python scripts/demo_reset.py --coba` untuk melihat dulu yang akan dihapus).

Cara manual:

1. Nyalakan MongoDB: `scripts\mongo-nyala` (sekali per sesi laptop).
2. Dari folder proyek, dengan venv aktif: `python -m uvicorn api.main:app --port 8000`.
3. Buka **`http://localhost:8000/app/`**.

| Halaman | Isi |
|---|---|
| `index.html` (Unggah) | pilih/seret audio + judul, tanggal, instansi → `POST /rapat` → progres dan nama tahap (cek tiap 2 detik) → kategori utama, topik dominan, kata kunci, draf notulen bertimestamp, transkrip per segmen (bisa dilipat; segmen `perlu_dicek` diberi tanda ⚠). Galat tampil dari `error.pesan`. Memuat ulang halaman tetap melanjutkan pemantauan (`?id=`). |
| `arsip.html` (Arsip & Pencarian) | kotak cari + filter kategori → `GET /rapat?q=` → daftar rapat dengan cuplikan, kata yang cocok disorot. Klik judul atau waktu cuplikan untuk membuka detail. |
| `rapat.html?id=…` | detail satu rapat (tampilan sama dengan hasil unggah); `#<id_segmen>` langsung membuka segmen itu. |
| `dashboard.html` (Dashboard) | kartu angka, **kotak rekomendasi**, grafik segmen per kategori, tren rapat per tahun, topik paling sering dibahas, kata kunci teratas, dan tabel topik dominan per rapat. Filter tanggal/kategori. Setiap grafik punya "Lihat tabel". |

Kalau halaman dibuka dari server lain (mis. Live Server di port 5500), JavaScript otomatis memanggil API di
`http://localhost:8000` (CORS sudah mengizinkan localhost). Untuk demo, klip `data/demo/demo_R11_pendidikan.wav`
(2,5 menit, tidak di-commit) selesai diproses dalam ±30 detik (model sudah dimuat saat server menyala; tanpa pemanasan
unggahan pertama ±70 detik). Rapat yang diunggah saat demo ikut tersimpan; supaya angka dashboard kembali seperti
semula, jalankan `demo_reset.bat`.
