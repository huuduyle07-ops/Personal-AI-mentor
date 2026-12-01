# Personal Accountability AI

[English](README.md) | [한국어](README.ko.md) | [Tiếng Việt](README.vi.md) | [Bahasa Indonesia](README.id.md)

Asisten pribadi untuk kompetisi SOL-AIM 2026. Bot Discord melacak satu target harian berulang untuk satu pengguna yang dikonfigurasi, menyimpan progres di SQLite, dan mengirim pengingat dalam zona waktu Asia/Seoul setelah pengguna mengaktifkannya. Pengguna harus menyetujui usulan perubahan target sebelum perubahan berlaku. Pesan Discord dikirim melalui Discord. Pemrosesan model menggunakan Ollama lokal dan bersifat opsional.

## Instalasi

Gunakan Python 3.11.9 atau lebih baru dan [uv](https://docs.astral.sh/uv/). Jalankan dari direktori utama repositori.

```powershell
uv sync --locked
# Buat .env hanya jika belum ada.
Copy-Item .env.example .env
uv run --locked python bot.py
```

Isi `DISCORD_TOKEN` dan `ALLOWED_USER_ID` secara lokal. Token hanya diperlukan untuk bot Discord. Undang bot dengan cakupan `bot` dan `applications.commands`, lalu izinkan pesan pribadi dari bot. Jalankan satu proses bot per basis data. Panduan pengujian Discord memuat contoh percakapan, konfirmasi, dan skenario saat Ollama tidak tersedia. [Panduan demo DM](docs/DISCORD_DM_DEMO.md)

| Variabel | Nilai bawaan atau fungsi |
| --- | --- |
| `DISCORD_TOKEN` | Token bot. Simpan secara privat. |
| `ALLOWED_USER_ID` | ID numerik pengguna Discord yang diizinkan. |
| `DISCORD_GUILD_ID` | Opsional, ID server pengembangan. |
| `DATABASE_PATH` | `data/accountability.db` |
| `MIDDAY_CHECKIN`, `EVENING_REVIEW` | `12:00`, `21:00` dalam KST |
| `OLLAMA_ENABLED` | `false` |
| `OLLAMA_URL` | `http://127.0.0.1:11434`, hanya alamat loopback |
| `OLLAMA_MODEL` | `qwen3:0.6b` secara bawaan. Tolok ukur percakapan juga menguji `qwen3:1.7b`. |
| `OLLAMA_VISION_MODEL` | `qwen2.5vl:3b` untuk membaca foto catatan |
| `OLLAMA_TIMEOUT` | 10 detik |

## Chat lokal dan dasbor

```powershell
uv run --locked python chat.py --db data/scratch.db
uv run --locked --extra dashboard streamlit run dashboard.py -- --db data/scratch.db --user 1
```

Chat terminal memakai alur percakapan yang sama dengan DM. Opsi `--db` pada contoh memilih basis data latihan. Tanpa opsi itu, chat dan dasbor memakai basis data yang dikonfigurasi. Jika ingin melihat catatan latihan yang sama pada kedua antarmuka, samakan juga ID pengguna dengan `--user 1` saat menjalankan chat.

Dasbor dibuka di `localhost:8501`. Dasbor menampilkan progres, kata yang perlu diulas, status personalisasi, pasangan kata yang sering tertukar, dan riwayat kebijakan check-in. Chat, kuis, dan impor yang disetujui dapat menulis ke SQLite. Transkripsi suara opsional memakai Whisper lokal untuk bahasa Inggris, Korea, dan Vietnam dengan model `small` sebagai bawaan. Model perlu diunduh sebelum transkripsi pertama.

Dokumentasi tersedia dalam bahasa Indonesia. Contoh DM dan tolok ukur percakapan yang terdokumentasi mencakup bahasa Inggris, Korea, dan Vietnam.

## Alur penggunaan

1. Buat target dengan `/setgoal title:Korean minutes:30`.
2. Aktifkan pengingat Discord dengan `/checkins action:enable midday:12:00 evening:21:00`. Gunakan `pause`, `resume`, atau `disable` untuk mengubah status pengingat.
3. Catat jumlah menit hari ini dengan `/report minutes:30`. Laporan berikutnya menggantikan total harian, sementara riwayat laporan tetap tersimpan.
4. Gunakan `/quiz` dan ikuti petunjuk `/answer`. Hasil kuis memverifikasi jawaban kosakata. Jumlah menit tetap berdasarkan laporan pengguna.
5. Gunakan `/recover reason:Unexpected work shift` untuk meminta usulan perubahan target hari ini. Tinjau dengan `/adjust proposal:<id> decision:approve` atau pilih `reject` maupun `cancel`.
6. Gunakan `/summary`, `/history`, `/focus`, dan `/recall` untuk meninjau progres serta rencana belajar.

Untuk menambah kosakata Korea–Inggris, kirim catatan teks atau foto ke DM, atau gunakan `/import <path>` di chat lokal. Periksa pasangan kata yang terdeteksi dan konfirmasikan sebelum menyimpan. `/quiz style:context` meminta kuis kalimat dalam Discord. Jika hasil model tidak lolos pemeriksaan, aplikasi memakai kartu kosakata.

## Status fitur dan penelitian

| Area | Status |
| --- | --- |
| Target, laporan, riwayat, pemulihan, kuis, pengingat, dan dasbor | Tersedia di MVP. Perutean berbasis aturan dan respons cadangan tetap bekerja saat Ollama mati. |
| Recall dan personalisasi | Regresi logistik memilih kata untuk diulas. Setelah lima ulasan yang memenuhi syarat, estimasi dapat dipersonalisasi dengan regularisasi terhadap model populasi. Bukti manfaat personalisasi terutama berasal dari simulasi. [Recall](experiments/forgetting_curve/REPORT.md) · [Personalisasi](experiments/personalization/REPORT.md) |
| LinUCB | `/policy` menampilkan rekomendasi. Shadow mode mengamati pengingat terjadwal dan hasilnya. Pengiriman tetap mengikuti jadwal tetap pengguna. [Simulasi](experiments/checkin_bandit/REPORT.md) |
| Model keputusan temporal dan knowledge tracing | LSTM dan GRU telah dievaluasi secara offline pada tugas masing-masing. Router bot tetap menggunakan aturan. [Model temporal](experiments/decision_model/results/REPORT.md) · [Knowledge tracing](experiments/knowledge_tracing/results/REPORT.md) |
| DST.1 dan DST.2A | Pelacakan dialog berbasis aturan dan persetujuan bernomor untuk perubahan target harian baru sudah tersedia. Baseline beku dan evaluator DST.2A telah diperiksa. Hasil tinjauan diterima sementara. DST.2B dan DST.2C ditunda hingga setelah pengumpulan akademik. [Laporan pembekuan](docs/PROJECT_FREEZE.md) |
| Hasil negatif offline | Router terlatih tertinggal dari aturan. QLoRA meningkatkan validitas JSON dengan ketepatan semantik yang masih rendah. Seluruh model guru dan varian dekomposisi gagal memenuhi kriteria. [Ringkasan penelitian](docs/RESEARCH_SUMMARY.md) |
| Phase 2B data guru | Pilot terpisah berisi 60 kandidat dalam 20 keluarga skenario yang menunggu anotasi independen. Belum ada data siap latih. [Pilot](experiments/dataset_acquisition/README.md) |
| SS.1 | Inspeksi hidden state dan intervensi satu neuron TinyLlama tersedia sebagai demonstrasi. Pengujian sistematis klaim spesialisasi semantik masih diperlukan. [Eksperimen](experiments/semantic_specialization/README.md) |

SQLite menyimpan data pribadi tanpa enkripsi bawaan. Batasi akses ke berkas basis data dan cadangkan saat bot berhenti. Percakapan pribadi tidak otomatis dikumpulkan untuk pelatihan. Model recall berasal dari jejak belajar Duolingo berlisensi CC BY-NC 4.0. [Bobot model dan asal data](models/recall_model.json)

## Pengujian dan notebook

```powershell
uv run --locked python -m pytest tests/ -q
uv run --locked --extra research python -m pytest tests/ -q
uv sync --locked --extra notebooks
```

Pengujian aplikasi memakai SQLite sementara dan simulasi Discord/Ollama. Pilih Python dari `.venv` sebagai kernel Jupyter. Notebook peninjauan membaca hasil yang sudah disimpan sehingga grafik dapat ditampilkan tanpa mengulang pelatihan dan evaluasi. [Peta notebook dan cara menjalankan eksperimen](experiments/README.md) · [Peta jalan penelitian](docs/RESEARCH_ROADMAP.id.md) · [Catatan implementasi](docs/IMPLEMENTATION_LOG.md)
