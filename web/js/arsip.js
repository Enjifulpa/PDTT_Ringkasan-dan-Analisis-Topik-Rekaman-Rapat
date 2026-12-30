/* Halaman arsip: GET /rapat?q=&kategori=&halaman= -> daftar hasil + cuplikan dengan kata yang cocok disorot. */
"use strict";

const PER_HALAMAN = 10;
const elQ = document.getElementById("q");
const elKat = document.getElementById("kategori");
elKat.insertAdjacentHTML("beforeend", URUTAN_KATEGORI.map((k) => `<option value="${k}">${esc(LABEL_KATEGORI[k])}</option>`).join(""));

// Sorot kata di `kata` (huruf besar/kecil diabaikan, hanya utuh sebagai kata). Teks di-escape dulu.
function sorot(teks, kata) {
  const aman = esc(teks);
  const daftar = [...new Set((kata || []).filter(Boolean))].sort((a, b) => b.length - a.length)
    .map((k) => esc(k).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!daftar.length) return aman;
  const pola = new RegExp(`(?<![\\p{L}\\p{N}])(${daftar.join("|")})(?![\\p{L}\\p{N}])`, "giu");
  return aman.replace(pola, "<mark>$1</mark>");
}

function itemHasil(h, q) {
  const topik = (h.topik_dominan || [])[0];
  const cuplikan = (h.cuplikan || []).map((c) => `
      <p><a class="waktu" href="rapat.html?id=${encodeURIComponent(h.id_rapat)}#${encodeURIComponent(c.id_segmen)}">${esc(c.waktu)}</a>
         ${sorot(c.teks, c.kata_cocok)}</p>`).join("");
  const ringkas = !q && h.ringkasan_singkat ? `<div class="cuplikan">${h.ringkasan_singkat.map((t) => `<p>${esc(t)}</p>`).join("")}</div>` : "";
  return `
    <article class="hasil-item">
      <h2><a href="rapat.html?id=${encodeURIComponent(h.id_rapat)}">${esc(h.judul || "(tanpa judul)")}</a></h2>
      <div class="meta">
        ${lencanaKategori(h.kategori_utama)}
        <span>${esc(fmtTanggal(h.tanggal))}</span>
        ${h.instansi_unit ? `<span>${esc(h.instansi_unit)}</span>` : ""}
        <span>${esc(fmtDurasi(h.durasi_detik))}</span>
        ${topik ? `<span>Topik: ${esc(topik.nama)}</span>` : ""}
        ${q && h.jumlah_segmen_cocok != null ? `<span>${fmtAngka(h.jumlah_segmen_cocok)} segmen cocok</span>` : ""}
      </div>
      <div style="margin-top:.45rem">${(h.kata_kunci || []).map((k) => `<span class="chip">${esc(k)}</span>`).join("")}</div>
      ${cuplikan ? `<div class="cuplikan">${cuplikan}</div>` : ringkas}
    </article>`;
}

async function cari(halaman = 1, simpanURL = true) {
  const q = elQ.value.trim();
  const kategori = elKat.value;
  const p = new URLSearchParams();
  if (q) p.set("q", q);
  if (kategori) p.set("kategori", kategori);
  if (halaman > 1) p.set("halaman", halaman);
  if (simpanURL) history.replaceState(null, "", p.toString() ? `?${p}` : location.pathname);
  p.set("per_halaman", PER_HALAMAN);
  const daftar = document.getElementById("daftar-hasil");
  const info = document.getElementById("ringkasan-hasil");
  const nav = document.getElementById("halaman-nav");
  info.textContent = "Mencari…";
  nav.innerHTML = "";
  try {
    const d = await ambilJSON(`/rapat?${p}`);
    const kat = kategori ? ` · kategori ${LABEL_KATEGORI[kategori] || kategori}` : "";
    info.innerHTML = q ? `<strong>${fmtAngka(d.total)}</strong> rapat cocok dengan “${esc(q)}”${esc(kat)}, urut paling relevan.`
                       : `<strong>${fmtAngka(d.total)}</strong> rapat${esc(kat)}, terbaru dulu.`;
    daftar.innerHTML = d.hasil.length ? d.hasil.map((h) => itemHasil(h, q)).join("")
      : `<div class="info-kosong">Tidak ada rapat yang cocok. Coba kata lain atau hapus filter kategori.</div>`;
    const jmlHal = Math.max(1, Math.ceil(d.total / d.per_halaman));
    if (jmlHal > 1) {
      nav.innerHTML = `<button class="sekunder" id="sebelum" ${d.halaman <= 1 ? "disabled" : ""}>‹ Sebelumnya</button>
        <span class="kecil">Halaman ${d.halaman} dari ${jmlHal}</span>
        <button class="sekunder" id="berikut" ${d.halaman >= jmlHal ? "disabled" : ""}>Berikutnya ›</button>`;
      document.getElementById("sebelum").onclick = () => cari(d.halaman - 1);
      document.getElementById("berikut").onclick = () => cari(d.halaman + 1);
    }
  } catch (g) {
    info.textContent = "";
    tampilkanGalat(daftar, g, "Pencarian gagal");
  }
}

document.getElementById("form-cari").addEventListener("submit", (e) => { e.preventDefault(); cari(1); });
elKat.addEventListener("change", () => cari(1));

const awal = new URLSearchParams(location.search);
elQ.value = awal.get("q") || "";
elKat.value = awal.get("kategori") || "";
cari(Number(awal.get("halaman")) || 1, false);
