/* Fungsi bersama: alamat API, ambil JSON + galat, format, dan tampilan hasil satu rapat. */
"use strict";

// Disajikan API di /app/ -> path relatif. Dibuka dari server lain (mis. Live Server) -> API lokal port 8000.
const API = location.pathname.startsWith("/app") ? "" : "http://localhost:8000";

const LABEL_KATEGORI = {
  tata_ruang: "Tata ruang", infrastruktur: "Infrastruktur", pendidikan: "Pendidikan",
  kesehatan: "Kesehatan", anggaran: "Anggaran", lainnya: "Lainnya",
};
const URUTAN_KATEGORI = ["tata_ruang", "infrastruktur", "pendidikan", "kesehatan", "anggaran", "lainnya"];
const LABEL_TAHAP = {
  praproses_audio: "Menyiapkan audio", transkripsi: "Mengubah suara menjadi teks",
  preprocessing: "Membersihkan teks", klasifikasi: "Menentukan kategori", topik: "Menentukan topik",
  ringkasan: "Menyusun kata kunci dan notulen", simpan: "Menyimpan hasil",
};
const URUTAN_TAHAP = Object.keys(LABEL_TAHAP);

class GalatAPI extends Error {
  constructor(status, kode, pesan, detail) {
    super(pesan);
    this.status = status; this.kode = kode; this.detail = detail || {};
  }
}

// Ambil JSON. Galat API ({error: {status, kode, pesan}}) -> GalatAPI dengan pesan yang boleh ditampilkan.
async function ambilJSON(path, opsi) {
  let resp;
  try {
    resp = await fetch(API + path, opsi);
  } catch (e) {
    throw new GalatAPI(0, "JARINGAN", "Server API tidak bisa dihubungi. Pastikan API berjalan (uvicorn) lalu coba lagi.");
  }
  let isi = null;
  try { isi = await resp.json(); } catch (e) { /* bukan JSON */ }
  if (!resp.ok) {
    const g = (isi && isi.error) || {};
    throw new GalatAPI(resp.status, g.kode || "KESALAHAN_SERVER", g.pesan || `Permintaan gagal (HTTP ${resp.status}).`, g.detail);
  }
  return isi;
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function tampilkanGalat(wadah, galat, judul) {
  wadah.innerHTML = `<div class="galat" role="alert"><strong>${esc(judul || "Terjadi galat")}</strong>${esc(galat.message || galat)}` +
    (galat.kode && galat.kode !== "JARINGAN" ? ` <span class="kecil">(${esc(galat.kode)})</span>` : "") + "</div>";
}

const fmtAngka = (x, d = 0) => Number(x ?? 0).toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });

function fmtDurasi(detik) {
  if (detik == null) return "–";
  if (detik < 600) {                       // audio pendek: menit + detik
    const mm = Math.floor(detik / 60), dd = Math.round(detik % 60);
    return mm ? `${mm} menit${dd ? ` ${dd} detik` : ""}` : `${dd} detik`;
  }
  const m = Math.round(detik / 60);
  return m >= 60 ? `${Math.floor(m / 60)} jam ${m % 60} menit` : `${m} menit`;
}

function fmtTanggal(t) {
  if (!t) return "tanpa tanggal";
  const d = new Date(t + "T00:00:00");
  return isNaN(d) ? t : d.toLocaleDateString("id-ID", { day: "numeric", month: "long", year: "numeric" });
}

const lencanaKategori = (k) => `<span class="lencana kat-${esc(k)}">${esc(LABEL_KATEGORI[k] || k || "–")}</span>`;

// Tandai link navigasi halaman yang sedang dibuka.
function tandaiNav() {
  const nama = location.pathname.split("/").pop() || "index.html";
  document.querySelectorAll(".nav a[href]").forEach((a) => {
    if (a.getAttribute("href") === nama) a.classList.add("aktif");
  });
}
document.addEventListener("DOMContentLoaded", tandaiNav);

function batangDaftar(baris) {
  // baris: [{label (HTML), persen (0–100), teks}]
  return `<ul class="batang-daftar">${baris.map((b) => `
    <li><span>${b.label}</span>
      <span class="jalur" title="${esc(b.teks)}"><span class="isi" style="width:${Math.max(1, Math.min(100, b.persen))}%"></span></span>
      <span class="angka-kanan">${esc(b.teks)}</span></li>`).join("")}</ul>`;
}

// Tampilan lengkap objek Rapat (dipakai halaman unggah dan detail).
function tampilkanRapat(wadah, r) {
  const segmen = r.segmen || [];
  const nCek = r.segmen_perlu_dicek ?? segmen.filter((s) => s.perlu_dicek).length;
  const kat = (r.kategori_distribusi || []).map((k) => ({
    label: lencanaKategori(k.kategori), persen: k.persen, teks: `${fmtAngka(k.persen, 1)}%`,
  }));
  const top = (r.topik_dominan || []).map((t) => ({
    label: `<span title="Topik ${esc(t.topik)}">#${esc(t.topik)} ${esc(t.nama)}</span>`,
    persen: t.bobot * 100, teks: fmtAngka(t.bobot, 2),
  }));
  const sumber = r.sumber && r.sumber.url ? ` · <a href="${esc(r.sumber.url)}" target="_blank" rel="noopener">sumber</a>` : "";
  wadah.innerHTML = `
    <section class="kartu">
      <div class="judul-rapat">
        <div>
          <h1>${esc(r.judul || "(tanpa judul)")}</h1>
          <div class="meta">
            <span>${esc(fmtTanggal(r.tanggal))}</span>
            ${r.instansi_unit ? `<span>${esc(r.instansi_unit)}</span>` : ""}
            <span>Durasi ${esc(fmtDurasi(r.durasi_detik))}</span>
            <span>${fmtAngka(r.jumlah_segmen ?? segmen.length)} segmen</span>
            <span class="kecil">ID ${esc(r.id_rapat)}${sumber}</span>
          </div>
        </div>
        <div style="text-align:right">
          <div class="kecil">Kategori utama</div>
          <div style="font-size:1.15rem">${lencanaKategori(r.kategori_utama)}</div>
        </div>
      </div>
    </section>
    <div class="grid-2">
      <section class="kartu"><h2>Distribusi kategori segmen</h2>${kat.length ? batangDaftar(kat) : '<p class="kecil">–</p>'}</section>
      <section class="kartu"><h2>Topik dominan</h2>${top.length ? batangDaftar(top) : '<p class="kecil">–</p>'}
        <p class="kecil" style="margin:.4rem 0 0">Bobot = rata-rata proporsi topik di segmen rapat (0–1).</p></section>
    </div>
    <section class="kartu" style="margin-top:1rem"><h2>Kata kunci</h2>
      ${(r.kata_kunci || []).map((k) => `<span class="chip">${esc(k)}</span>`).join("") || '<p class="kecil">–</p>'}</section>
    <section class="kartu"><h2>Ringkasan (draf notulen)</h2>
      <p class="kecil" style="margin-top:-.4rem">Kalimat terpilih dari rapat (ringkasan ekstraktif), urut waktu.</p>
      <ol class="notulen">${(r.ringkasan || []).map((k) => `
        <li><span class="waktu">${esc(k.waktu)}</span><span>${esc(k.teks)}</span></li>`).join("") || "<li>–</li>"}</ol>
    </section>
    <section class="kartu"><h2>Transkrip</h2>
      ${nCek ? `<p class="peringatan">⚠ ${fmtAngka(nCek)} dari ${fmtAngka(segmen.length)} segmen perlu dicek: skor keyakinan kategori &lt; 0,5.</p>`
             : '<p class="kecil">Semua segmen punya skor keyakinan kategori ≥ 0,5.</p>'}
      <details>
        <summary>Transkrip per segmen (${fmtAngka(segmen.length)} segmen${nCek ? `, ⚠ ${fmtAngka(nCek)} perlu dicek` : ""})</summary>
        ${segmen.map((s) => `
          <div class="segmen${s.perlu_dicek ? " perlu-dicek" : ""}" id="${esc(s.id_segmen)}">
            <span class="waktu">${esc(s.waktu)}</span>
            <div>
              <div class="kepala">${lencanaKategori(s.kategori)}
                <span>keyakinan ${fmtAngka(s.skor_keyakinan, 2)}</span>
                ${s.perlu_dicek ? '<span class="peringatan" title="Skor keyakinan < 0,5: kategori belum pasti">⚠ perlu dicek</span>' : ""}
              </div>
              <div>${esc(s.teks)}</div>
            </div>
          </div>`).join("")}
      </details>
      <details>
        <summary>Teks utuh</summary>
        <div class="teks-utuh">${esc(r.transkrip)}</div>
      </details>
      <p class="kecil" style="margin-bottom:0">Nama orang, nomor HP, NIK, dan email sudah disamarkan ([NAMA], [NOHP], [NIK], [EMAIL]).
        Model: ${esc(Object.entries(r.model || {}).map(([k, v]) => `${k} ${v}`).join(" · "))}</p>
    </section>`;
}
