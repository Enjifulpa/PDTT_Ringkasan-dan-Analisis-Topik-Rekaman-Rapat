/* Dashboard: GET /statistik/topik -> kartu angka, rekomendasi, grafik kategori/topik/tren, kata kunci, tabel. */
"use strict";

// Satu warna untuk grafik satu-seri; warna kategori tetap per entitas (urutan palet tervalidasi, "lainnya" abu-abu).
const WARNA_SERI = "#257de0";
const WARNA_KATEGORI = {
  tata_ruang: "#257de0", infrastruktur: "#f47230", pendidikan: "#00b894",
  kesehatan: "#f2a600", anggaran: "#ee7fac", lainnya: "#9aa3ad",
};
Chart.defaults.font.family = getComputedStyle(document.documentElement).fontFamily;
Chart.defaults.color = "#5f6368";
Chart.defaults.borderColor = "#eef0f3";
Chart.defaults.plugins.tooltip.backgroundColor = "#17324d";
Chart.defaults.plugins.tooltip.padding = 10;

const elKat = document.getElementById("kategori");
elKat.insertAdjacentHTML("beforeend", URUTAN_KATEGORI.map((k) => `<option value="${k}">${esc(LABEL_KATEGORI[k])}</option>`).join(""));
const grafik = {};

function gambar(id, config) {
  if (grafik[id]) grafik[id].destroy();
  grafik[id] = new Chart(document.getElementById(id), config);
}

function tabel(kolom, baris) {
  return `<table><thead><tr>${kolom.map((k) => `<th class="${k.num ? "num" : ""}">${esc(k.judul)}</th>`).join("")}</tr></thead>
    <tbody>${baris.map((b) => `<tr>${b.map((v, i) => `<td class="${kolom[i].num ? "num" : ""}">${v}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

// tautan API (mis. /rapat?q=tanah) -> halaman arsip web
function tautanWeb(t) {
  if (!t) return null;
  const u = new URL(t, location.origin);
  return u.pathname === "/rapat" ? `arsip.html${u.search}` : null;
}

const opsiBatangHorizontal = (judulX) => ({
  indexAxis: "y", responsive: true, maintainAspectRatio: false,
  plugins: { legend: { display: false } },
  scales: {
    x: { beginAtZero: true, title: { display: true, text: judulX }, ticks: { precision: 0 } },
    y: { grid: { display: false } },
  },
});

function tampilkan(d) {
  const r = d.ringkasan;
  document.getElementById("model-topik").textContent = d.model_topik ? `Model topik: ${d.model_topik}.` : "";
  document.getElementById("angka").innerHTML = [
    [fmtAngka(r.jumlah_rapat), "rapat diproses"],
    [fmtAngka(r.total_durasi_menit / 60, 1), "jam rekaman"],
    [fmtAngka(r.jumlah_segmen), "segmen transkrip (±30 detik)"],
    [`${fmtAngka(d.keyakinan.persen, 1)}%`, `segmen berkeyakinan rendah (skor < ${fmtAngka(d.keyakinan.ambang, 1)})`],
  ].map(([n, l]) => `<div class="angka"><div class="nilai">${esc(n)}</div><div class="label">${esc(l)}</div></div>`).join("");

  // ---- rekomendasi
  document.getElementById("rekomendasi").innerHTML = (d.rekomendasi || []).map((x) => {
    const link = tautanWeb(x.tautan);
    return `<div class="rek-item ${x.tingkat === "perhatian" ? "perhatian" : ""}">
      <span class="ikon" aria-hidden="true">${x.tingkat === "perhatian" ? "⚠️" : "ℹ️"}</span>
      <div><strong>${esc(x.judul)}</strong><p>${esc(x.pesan)}${link ? ` <a href="${esc(link)}">Lihat rapat terkait ›</a>` : ""}</p></div>
    </div>`;
  }).join("") || '<p class="kecil">Belum ada rekomendasi (data belum cukup).</p>';

  // ---- kategori
  const kat = d.kategori || [];
  gambar("grafik-kategori", {
    type: "bar",
    data: { labels: kat.map((k) => LABEL_KATEGORI[k.kategori] || k.kategori),
      datasets: [{ label: "Segmen", data: kat.map((k) => k.jumlah_segmen), backgroundColor: WARNA_SERI,
        borderRadius: 4, borderSkipped: "start", barPercentage: 0.7 }] },
    options: { ...opsiBatangHorizontal("jumlah segmen"),
      plugins: { legend: { display: false }, tooltip: { callbacks: {
        label: (c) => ` ${fmtAngka(c.raw)} segmen (${fmtAngka(kat[c.dataIndex].persen, 1)}%) · utama di ${kat[c.dataIndex].jumlah_rapat_utama} rapat` } } } },
  });
  document.getElementById("tabel-kategori").innerHTML = tabel(
    [{ judul: "Kategori" }, { judul: "Segmen", num: 1 }, { judul: "%", num: 1 }, { judul: "Rapat (kategori utama)", num: 1 }],
    kat.map((k) => [lencanaKategori(k.kategori), fmtAngka(k.jumlah_segmen), fmtAngka(k.persen, 1), fmtAngka(k.jumlah_rapat_utama)]));

  // ---- tren tahunan (bertumpuk per kategori utama)
  const tren = d.tren_tahunan || [];
  const katTren = URUTAN_KATEGORI.filter((k) => tren.some((t) => t.kategori_utama[k]));
  gambar("grafik-tren", {
    type: "bar",
    data: { labels: tren.map((t) => t.tahun),
      datasets: katTren.map((k) => ({ label: LABEL_KATEGORI[k], data: tren.map((t) => t.kategori_utama[k] || 0),
        backgroundColor: WARNA_KATEGORI[k], borderColor: "#ffffff", borderWidth: { top: 2 }, borderSkipped: "bottom",
        barPercentage: 0.6 })) },
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, boxHeight: 12 } },
        tooltip: { mode: "index", callbacks: { footer: (it) => `Total: ${it.reduce((a, b) => a + b.raw, 0)} rapat` } } },
      scales: { x: { stacked: true, grid: { display: false } },
        y: { stacked: true, beginAtZero: true, ticks: { precision: 0 }, title: { display: true, text: "jumlah rapat" } } } },
  });
  document.getElementById("tabel-tren").innerHTML = tabel(
    [{ judul: "Tahun" }, { judul: "Rapat", num: 1 }, { judul: "Kategori utama" }],
    tren.map((t) => [esc(t.tahun), fmtAngka(t.jumlah_rapat),
      Object.entries(t.kategori_utama).map(([k, n]) => `${esc(LABEL_KATEGORI[k] || k)} ${n}`).join(", ")]));

  // ---- topik
  const topik = d.topik || [];
  gambar("grafik-topik", {
    type: "bar",
    data: { labels: topik.map((t) => `#${t.topik} ${t.nama}`),
      datasets: [{ label: "Segmen", data: topik.map((t) => t.jumlah_segmen), backgroundColor: WARNA_SERI,
        borderRadius: 4, borderSkipped: "start", barPercentage: 0.7 }] },
    options: { ...opsiBatangHorizontal("jumlah segmen"),
      plugins: { legend: { display: false }, tooltip: { callbacks: {
        label: (c) => ` ${fmtAngka(c.raw)} segmen (${fmtAngka(topik[c.dataIndex].persen, 1)}%)`,
        afterLabel: (c) => {
          const t = topik[c.dataIndex];
          return [`Kata kunci: ${t.kata_kunci.slice(0, 6).join(", ")}`,
            t.jumlah_rapat_dominan ? `Dominan di ${t.jumlah_rapat_dominan} rapat: ${t.rapat_dominan.join(", ")}` : "Belum dominan di rapat mana pun"];
        } } } } },
  });
  document.getElementById("tabel-topik").innerHTML = tabel(
    [{ judul: "Topik" }, { judul: "Kata kunci" }, { judul: "Segmen", num: 1 }, { judul: "%", num: 1 }, { judul: "Dominan di rapat" }],
    topik.map((t) => [`#${esc(t.topik)} ${esc(t.nama)}`, esc(t.kata_kunci.join(", ")), fmtAngka(t.jumlah_segmen),
      fmtAngka(t.persen, 1), esc((t.rapat_dominan || []).join(", ") || "–")]));

  // ---- kata kunci teratas: kata kunci topik, dibobot jumlah segmen topiknya
  const bobot = new Map();
  topik.forEach((t) => t.kata_kunci.forEach((k, i) => {
    const b = t.jumlah_segmen * (1 - i / (t.kata_kunci.length + 1));
    if (!bobot.has(k) || bobot.get(k).b < b) bobot.set(k, { b, t });
  }));
  const teratas = [...bobot.entries()].sort((a, b) => b[1].b - a[1].b).slice(0, 24);
  const maks = teratas.length ? teratas[0][1].b : 1;
  document.getElementById("kata-kunci").innerHTML = teratas.map(([k, v]) =>
    `<a class="chip" href="arsip.html?q=${encodeURIComponent(k)}" title="Topik #${v.t.topik} ${esc(v.t.nama)}"
        style="font-size:${(0.82 + 0.45 * v.b / maks).toFixed(2)}rem">${esc(k)}</a>`).join("") || '<p class="kecil">–</p>';

  // ---- tabel per rapat
  document.getElementById("tabel-rapat").innerHTML = tabel(
    [{ judul: "Rapat" }, { judul: "Tanggal" }, { judul: "Kategori utama" }, { judul: "Topik dominan" }, { judul: "Bobot", num: 1 }],
    (d.topik_per_rapat || []).map((x) => [
      `<a href="rapat.html?id=${encodeURIComponent(x.id_rapat)}">${esc(x.judul || x.id_rapat)}</a>`,
      esc(x.tanggal || "–"), lencanaKategori(x.kategori_utama),
      x.topik_dominan ? `#${esc(x.topik_dominan.topik)} ${esc(x.topik_dominan.nama)}` : "–",
      x.topik_dominan ? fmtAngka(x.topik_dominan.bobot, 2) : "–"]));
}

async function muat() {
  const p = new URLSearchParams();
  for (const f of ["dari", "sampai", "kategori"]) {
    const v = document.getElementById(f).value;
    if (v) p.set(f, v);
  }
  history.replaceState(null, "", p.toString() ? `?${p}` : location.pathname);
  document.getElementById("galat").innerHTML = "";
  try {
    tampilkan(await ambilJSON(`/statistik/topik${p.toString() ? `?${p}` : ""}`));
  } catch (g) {
    tampilkanGalat(document.getElementById("galat"), g, "Data dashboard tidak bisa dimuat");
  }
}

document.getElementById("form-filter").addEventListener("submit", (e) => { e.preventDefault(); muat(); });
document.getElementById("reset").addEventListener("click", () => {
  document.getElementById("form-filter").reset();
  muat();
});
const awal = new URLSearchParams(location.search);
for (const f of ["dari", "sampai", "kategori"]) document.getElementById(f).value = awal.get(f) || "";
muat();
