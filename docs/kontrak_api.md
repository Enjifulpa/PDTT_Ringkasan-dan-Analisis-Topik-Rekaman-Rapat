# Kontrak API — Notulen Rapat Otomatis (PDTT Kasus 7, tahap M3)

Dokumen ini untuk anggota yang membuat web. Bentuk JSON di sini mengikat: web boleh dikerjakan memakai contoh di
`api/mock/` sebelum API selesai.

- **Base URL (lokal):** `http://localhost:8000`
- **Format:** JSON UTF-8. Nama field `snake_case` bahasa Indonesia. Tanggal `YYYY-MM-DD`, waktu `ISO 8601`.
- **Waktu dalam rapat:** `start`/`end` dalam detik sejak awal audio (angka), `waktu` = `HH:MM:SS` untuk ditampilkan.
- **Data pribadi:** semua teks sudah dianonimkan. Nama orang = `[NAMA]`, nomor HP = `[NOHP]`, NIK = `[NIK]`,
  email = `[EMAIL]`. Web cukup menampilkan apa adanya.
- **Dokumentasi interaktif** (setelah API jalan): `http://localhost:8000/docs`.
- **CORS:** API mengizinkan `http://localhost:*` selama pengembangan.

| Metode | Path | Kegunaan |
|---|---|---|
| `POST` | `/rapat` | unggah audio rapat → transkrip, kategori, topik, kata kunci, ringkasan |
| `GET` | `/rapat?q=` | cari dan daftar rapat |
| `GET` | `/statistik/topik` | data dashboard: topik, kategori, tren, dan rekomendasi |
| `GET` | `/rapat/{id_rapat}` | status proses dan hasil lengkap satu rapat |

---

## 1. `POST /rapat` — unggah rapat baru

**Request:** `multipart/form-data`

| Field | Wajib | Tipe | Keterangan |
|---|---|---|---|
| `berkas` | ya | file | audio rapat: WAV, MP3, M4A, OGG, atau FLAC; maks. 100 MB |
| `judul` | tidak | teks | maks. 200 karakter |
| `tanggal` | tidak | teks | `YYYY-MM-DD` |
| `instansi_unit` | tidak | teks | maks. 100 karakter |
| `sumber_url` | tidak | teks | URL video/rekaman asli |

Validasi berkas dilakukan sebelum diproses: ekstensi **dan** tipe isi (MIME/header berkas) harus audio yang
didukung, dan ukurannya ≤ 100 MB. Batas durasi audio ditentukan di Tahap C (lihat catatan di bawah).

**Respons.** Transkripsi di CPU butuh waktu (Whisper `small`: ±0,2× durasi audio, jadi rapat 20 menit ±4–5 menit),
sehingga bentuk respons bergantung pada keputusan di Tahap C:

| Pilihan | Respons `POST /rapat` | Cara web mendapat hasil |
|---|---|---|
| **Diproses di background** (usulan) | `202 Accepted` + status `antre` (`post_rapat_202_diterima.json`) | memanggil `GET /rapat/{id_rapat}` tiap beberapa detik sampai `status` = `selesai` atau `gagal` |
| Diproses langsung | `201 Created` + objek **Rapat** lengkap (`get_rapat_id_selesai.json`) | langsung dari respons (permintaan menunggu beberapa menit) |

Objek **Rapat** sama untuk kedua pilihan, jadi tampilan hasil di web tidak perlu diubah.

### Objek status (pilihan background)

| Field | Tipe | Keterangan |
|---|---|---|
| `id_rapat` | teks | id dari server, mis. `U20261222-0001` (data contoh notebook memakai `R02`…`R19`) |
| `status` | teks | `antre` → `diproses` → `selesai` / `gagal` |
| `tahap` | teks | saat `diproses`/`gagal`: `praproses_audio`, `transkripsi`, `analisis`, `simpan` |
| `progres_persen` | angka | perkiraan 0–100 |
| `posisi_antrean`, `perkiraan_selesai_detik` | angka | hanya saat `antre` |
| `tautan_status` | teks | path untuk dicek ulang |
| `error` | objek | hanya saat `gagal` (bentuk sama dengan galat di §5) |

Saat `status` = `selesai`, `GET /rapat/{id_rapat}` mengembalikan objek **Rapat**.

### Objek Rapat (hasil lengkap)

| Field | Tipe | Keterangan |
|---|---|---|
| `id_rapat` | teks | |
| `status` | teks | `selesai` |
| `judul`, `tanggal`, `instansi_unit` | teks / `null` | dari isian unggah |
| `sumber` | objek | `{url, channel, lisensi}` |
| `durasi_detik` | angka | durasi audio |
| `kategori_utama` | teks | kategori dengan segmen terbanyak |
| `kategori_distribusi` | array | `[{kategori, jumlah_segmen, persen}]`, urut terbanyak |
| `topik_dominan` | array | 3 topik teratas: `[{topik, nama, bobot}]`; `bobot` = rata-rata proporsi topik (0–1) |
| `kata_kunci` | array teks | 10 kata/frasa kunci |
| `ringkasan` | array | notulen: `[{start, end, waktu, teks}]`, urut waktu (kalimat asli, ekstraktif) |
| `transkrip` | teks | transkrip lengkap |
| `jumlah_segmen`, `segmen_perlu_dicek` | angka | |
| `segmen` | array | unit ±30 detik: `[{id_segmen, start, end, waktu, teks, kategori, skor_keyakinan, perlu_dicek}]` |
| `model` | objek | `{whisper, klasifikasi, topik, ringkasan}` (versi model yang dipakai) |
| `dibuat_pada` | teks | ISO 8601 |

- **Kategori:** `tata_ruang`, `infrastruktur`, `pendidikan`, `kesehatan`, `anggaran`, `lainnya`.
- **`skor_keyakinan`** (0–1) dari model klasifikasi. `perlu_dicek = true` kalau skor < 0,5; tampilkan penanda,
  misalnya ikon peringatan, supaya pengguna tahu kategori segmen itu belum pasti.
- **Topik:** `nama` dibuat otomatis dari 3 kata teratas topik (kata dasar hasil stemming, mis. `didik / masa / guru`).

---

## 2. `GET /rapat` — cari dan daftar rapat

| Parameter | Default | Keterangan |
|---|---|---|
| `q` | – | kata pencarian. Kosong = semua rapat, terbaru dulu |
| `kategori` | – | filter `kategori_utama` |
| `dari`, `sampai` | – | filter tanggal rapat, `YYYY-MM-DD` |
| `halaman` | 1 | mulai dari 1 |
| `per_halaman` | 10 | maks. 50 |

**Pencarian:** tidak membedakan huruf besar/kecil, mencari di judul, kata kunci, ringkasan, dan teks segmen. Hasil
diurutkan menurut `skor_relevansi` (makin besar makin relevan; nilainya relatif, jangan ditampilkan sebagai persen).

**Respons `200`:** `{q, filter, total, halaman, per_halaman, hasil: [...]}`. Tiap item `hasil`:

| Field | Keterangan |
|---|---|
| `id_rapat`, `judul`, `tanggal`, `instansi_unit`, `durasi_detik`, `kategori_utama` | |
| `topik_dominan` | 1 topik teratas |
| `kata_kunci` | 5 teratas |
| `ringkasan_singkat` | 3 kalimat pertama notulen |
| `skor_relevansi`, `jumlah_segmen_cocok` | hanya kalau `q` diisi |
| `cuplikan` | hanya kalau `q` diisi: maks. 3 segmen `[{id_segmen, start, waktu, teks, kata_cocok, kategori}]`. Web menyorot kata di `kata_cocok` |

Detail satu rapat: `GET /rapat/{id_rapat}` (objek **Rapat**).

Contoh: `get_rapat_q_tanah.json` (`?q=tanah`), `get_rapat_semua.json` (tanpa `q`).

---

## 3. `GET /statistik/topik` — data dashboard

| Parameter | Keterangan |
|---|---|
| `dari`, `sampai` | filter tanggal rapat (`YYYY-MM-DD`) |
| `kategori` | hanya rapat dengan `kategori_utama` ini |

**Respons `200`:**

| Field | Isi | Usulan tampilan |
|---|---|---|
| `ringkasan` | `{jumlah_rapat, total_durasi_menit, jumlah_segmen}` | kartu angka |
| `model_topik` | nama model topik (mis. `NMF k=11`) | keterangan kecil |
| `topik` | `[{topik, nama, kata_kunci, jumlah_segmen, persen, jumlah_rapat_dominan, rapat_dominan}]`, urut terbanyak | grafik batang "topik paling sering dibahas" |
| `kategori` | `[{kategori, jumlah_segmen, persen, jumlah_rapat_utama}]` | donat/batang |
| `topik_per_rapat` | `[{id_rapat, judul, tanggal, kategori_utama, topik_dominan}]` | tabel atau heatmap |
| `tren_tahunan` | `[{tahun, jumlah_rapat, kategori_utama: {kategori: jumlah}}]` | batang bertumpuk per tahun |
| `keyakinan` | `{ambang, segmen_keyakinan_rendah, persen}` | indikator mutu |
| `rekomendasi` | lihat di bawah | panel "rekomendasi" |

**`rekomendasi`** — daftar `[{jenis, tingkat, judul, pesan, tautan}]`, dibuat dengan aturan sederhana:

| `jenis` | Muncul kalau | `tingkat` |
|---|---|---|
| `topik_teratas` | selalu: topik dengan segmen terbanyak | `info` |
| `isu_lintas_rapat` | ada topik yang dominan di ≥ 2 rapat | `info` |
| `kategori_terbanyak` | selalu: kategori dengan segmen terbanyak, selain `lainnya` (kategori sisa) | `info` |
| `keyakinan_rendah` | ≥ 20% segmen punya skor keyakinan < 0,5 | `perhatian` |
| `metadata_kurang` | ada rapat tanpa tanggal (tidak masuk tren) | `perhatian` |

Contoh rekomendasi `perhatian` (tidak muncul di data contoh karena hanya 12,4% segmen berkeyakinan rendah):

```json
{"jenis": "keyakinan_rendah", "tingkat": "perhatian", "judul": "23,5% segmen berkeyakinan rendah",
 "pesan": "97 segmen punya skor keyakinan < 0,5. Periksa kategorinya sebelum dipakai untuk laporan; kalau banyak yang salah, tambah label dan latih ulang model.",
 "tautan": null}
```

`tautan` (boleh `null`) adalah path API untuk melihat detailnya, mis. `/rapat?q=tanah`. Web bisa menjadikannya link ke
halaman pencarian. `tingkat` menentukan warna: `info` netral, `perhatian` kuning.

Contoh: `get_statistik_topik.json`.

---

## 4. Contoh JSON (`api/mock/`)

Semua dibuat dari hasil notebook (14 rapat, sudah dianonimkan) oleh `api/mock/buat_mock.py`. Teks panjang dipotong
(`…`) supaya file kecil, dan `skor_relevansi` dihitung sederhana. Nilai dari API asli akan berbeda, tetapi bentuknya sama.

| File | Endpoint |
|---|---|
| `post_rapat_202_diterima.json` | `POST /rapat` (pilihan background) |
| `get_rapat_id_diproses.json`, `get_rapat_id_gagal.json` | `GET /rapat/{id}` saat diproses / gagal |
| `get_rapat_id_selesai.json` | objek **Rapat** (`GET /rapat/{id}`, atau `POST /rapat` pilihan langsung) |
| `get_rapat_q_tanah.json`, `get_rapat_semua.json` | `GET /rapat` |
| `get_statistik_topik.json` | `GET /statistik/topik` |
| `error_*.json` | contoh galat |

---

## 5. Galat

Semua galat memakai bentuk yang sama:

```json
{"error": {"status": 413, "kode": "BERKAS_TERLALU_BESAR", "pesan": "Ukuran berkas melebihi batas 100 MB.", "detail": {}}}
```

| Status | `kode` | Kapan |
|---|---|---|
| 400 | `BERKAS_KOSONG` | field `berkas` tidak ada atau 0 byte |
| 404 | `RAPAT_TIDAK_DITEMUKAN` | `id_rapat` tidak ada |
| 413 | `BERKAS_TERLALU_BESAR` | > 100 MB |
| 415 | `TIPE_TIDAK_DIDUKUNG` | bukan WAV/MP3/M4A/OGG/FLAC |
| 422 | `VALIDASI_GAGAL` | isian/parameter tidak valid (mis. format tanggal) |
| 422 | `AUDIO_TIDAK_TERBACA` | berkas rusak atau tidak bisa didekode |
| 422 | `DURASI_TERLALU_PANJANG` | melebihi batas durasi (kalau batas durasi dipakai) |
| 503 | `DATABASE_TIDAK_TERSEDIA` | MongoDB tidak bisa dihubungi |
| 500 | `KESALAHAN_SERVER` | kesalahan lain |

`pesan` boleh langsung ditampilkan ke pengguna. `detail` untuk debugging.

---

## 6. Yang belum diputuskan (Tahap C)

- Diproses di background (`202` + `GET /rapat/{id_rapat}`) atau langsung (`201`).
- Batas durasi audio (mis. 30 menit untuk demo).
