/* Halaman unggah: POST /rapat -> polling GET /rapat/{id} tiap 2 detik -> tampilkan hasil. */
"use strict";

const JEDA_POLLING_MS = 2000;
const $ = (id) => document.getElementById(id);
let pollingAktif = null;

function pilihBerkas(f) {
  $("nama-berkas").textContent = f ? `${f.name} · ${(f.size / 1048576).toLocaleString("id-ID", { maximumFractionDigits: 1 })} MB` : "";
}

$("berkas").addEventListener("change", (e) => pilihBerkas(e.target.files[0]));
const zona = $("zona-berkas");
["dragenter", "dragover"].forEach((ev) => zona.addEventListener(ev, (e) => { e.preventDefault(); zona.classList.add("seret"); }));
["dragleave", "drop"].forEach((ev) => zona.addEventListener(ev, (e) => { e.preventDefault(); zona.classList.remove("seret"); }));
zona.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) { $("berkas").files = e.dataTransfer.files; pilihBerkas(e.dataTransfer.files[0]); }
});

$("form-unggah").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("galat-form").innerHTML = "";
  const berkas = $("berkas").files[0];
  if (!berkas) { tampilkanGalat($("galat-form"), "Pilih berkas audio terlebih dahulu.", "Berkas belum dipilih"); return; }
  const data = new FormData();
  data.append("berkas", berkas);
  for (const f of ["judul", "tanggal", "instansi_unit"]) {
    const v = $(f).value.trim();
    if (v) data.append(f, v);
  }
  $("tombol-kirim").disabled = true;
  $("tombol-kirim").textContent = "Mengunggah…";
  try {
    const st = await ambilJSON("/rapat", { method: "POST", body: data });
    history.replaceState(null, "", `?id=${encodeURIComponent(st.id_rapat)}`);
    mulaiPantau(st);
  } catch (g) {
    tampilkanGalat($("galat-form"), g, "Unggahan ditolak");
  } finally {
    $("tombol-kirim").disabled = false;
    $("tombol-kirim").textContent = "Unggah dan proses";
  }
});

$("tombol-ulang").addEventListener("click", () => {
  history.replaceState(null, "", location.pathname);
  $("hasil").innerHTML = "";
  $("kartu-status").classList.add("tersembunyi");
  $("kartu-form").classList.remove("tersembunyi");
  $("form-unggah").reset();
  pilihBerkas(null);
});

function tampilkanStatus(st) {
  const persen = st.status === "selesai" ? 100 : Math.round(st.progres_persen ?? 0);
  $("progres-isi").style.width = `${persen}%`;
  $("progres").setAttribute("aria-valuenow", persen);
  $("status-id").textContent = `ID ${st.id_rapat}`;
  if (st.berkas) {
    $("status-berkas").textContent = `${st.berkas.nama} · audio ${fmtDurasi(st.berkas.durasi_detik)}`;
  }
  const idx = URUTAN_TAHAP.indexOf(st.tahap);
  if (st.status === "antre") {
    $("status-judul").textContent = "Menunggu giliran…";
    $("status-tahap").textContent = `Dalam antrean (posisi ${st.posisi_antrean ?? 1}) · 0%`;
  } else if (st.status === "diproses") {
    $("status-judul").textContent = "Memproses rapat…";
    $("status-tahap").textContent = `Tahap ${st.tahap_ke ?? idx + 1} dari ${st.jumlah_tahap ?? URUTAN_TAHAP.length}: ` +
      `${LABEL_TAHAP[st.tahap] || st.tahap} · ${persen}%`;
  } else if (st.status === "selesai") {
    $("status-judul").textContent = "Selesai ✔";
    $("status-tahap").textContent = "Semua tahap selesai · 100%";
  } else if (st.status === "gagal") {
    $("status-judul").textContent = "Proses gagal";
    $("status-tahap").textContent = st.tahap ? `Berhenti di tahap: ${LABEL_TAHAP[st.tahap] || st.tahap}` : "";
  }
  const sisa = st.perkiraan_selesai_detik;
  $("status-sisa").textContent = (st.status === "antre" || st.status === "diproses") && sisa != null
    ? `perkiraan sisa ±${sisa >= 90 ? `${Math.round(sisa / 60)} menit` : `${Math.max(1, Math.round(sisa))} detik`}` : "";
  const selesaiSampai = st.status === "selesai" ? URUTAN_TAHAP.length : (st.status === "antre" ? 0 : idx);
  $("tahap-daftar").innerHTML = URUTAN_TAHAP.map((t, i) => {
    const kls = i < selesaiSampai ? "selesai" : (i === idx && st.status === "diproses" ? "berjalan" : "");
    return `<li class="${kls}">${i < selesaiSampai ? "✓ " : ""}${esc(LABEL_TAHAP[t])}</li>`;
  }).join("");
}

function mulaiPantau(stAwal) {
  if (pollingAktif) clearTimeout(pollingAktif);
  $("kartu-form").classList.add("tersembunyi");
  $("kartu-status").classList.remove("tersembunyi");
  $("aksi-ulang").classList.add("tersembunyi");
  $("galat-status").innerHTML = "";
  $("hasil").innerHTML = "";
  tampilkanStatus(stAwal);
  const id = stAwal.id_rapat;
  let gagalBeruntun = 0;
  const putaran = async () => {
    try {
      const st = await ambilJSON(`/rapat/${encodeURIComponent(id)}`);
      gagalBeruntun = 0;
      $("galat-status").innerHTML = "";
      tampilkanStatus(st);
      if (st.status === "selesai") {
        $("aksi-ulang").classList.remove("tersembunyi");
        tampilkanRapat($("hasil"), st);
        $("hasil").scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }
      if (st.status === "gagal") {
        tampilkanGalat($("galat-status"), st.error ? st.error.pesan : "Proses gagal.", "Rapat gagal diproses");
        $("aksi-ulang").classList.remove("tersembunyi");
        return;
      }
    } catch (g) {
      if (g.status === 404) {
        tampilkanGalat($("galat-status"), g, "Rapat tidak ditemukan");
        $("aksi-ulang").classList.remove("tersembunyi");
        return;
      }
      gagalBeruntun += 1;   // gangguan sesaat: tetap mencoba, beri tahu pengguna
      tampilkanGalat($("galat-status"), g, `Gagal mengecek status (percobaan ${gagalBeruntun}), mencoba lagi…`);
    }
    pollingAktif = setTimeout(putaran, JEDA_POLLING_MS);
  };
  pollingAktif = setTimeout(putaran, stAwal.status === "selesai" ? 0 : JEDA_POLLING_MS);
}

// ?id=... : lanjutkan memantau (mis. setelah halaman dimuat ulang) atau tampilkan hasil yang sudah selesai.
const idAwal = new URLSearchParams(location.search).get("id");
if (idAwal) {
  ambilJSON(`/rapat/${encodeURIComponent(idAwal)}`)
    .then((st) => mulaiPantau(st))
    .catch((g) => tampilkanGalat($("galat-form"), g, "Rapat tidak bisa dibuka"));
}
