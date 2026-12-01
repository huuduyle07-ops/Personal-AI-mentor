# Peta jalan penelitian Personal Accountability AI

[English](RESEARCH_ROADMAP.md) | [한국어](RESEARCH_ROADMAP.ko.md) | [Tiếng Việt](RESEARCH_ROADMAP.vi.md) | [Bahasa Indonesia](RESEARCH_ROADMAP.id.md)

Tujuannya adalah menguji apakah asisten ringan dapat mendukung kebiasaan belajar dan kemajuan harian dengan sedikit panggilan model, sambil menjaga kendali pengguna dan keandalan pengingat. Dokumen ini merangkum posisi saat ini dan langkah penelitian. Rancangan arsitektur v0.2, termasuk diagram, kontrak keputusan, dan pertanyaan awal, tersedia dalam versi bahasa Inggris. [Rancangan v0.2](RESEARCH_ROADMAP.md)

## MVP dan kebijakan yang berjalan

Bot satu pengguna sudah memiliki pencatatan progres, penyimpanan SQLite, pengingat Discord KST yang diaktifkan pengguna, peninjauan harian, kuis, serta persetujuan untuk perubahan target hari ini. Chat terminal dan dasbor Streamlit memakai alur percakapan yang sama. Saran Ollama bersifat opsional dan dibatasi pada tindakan yang diizinkan oleh aplikasi. `DEFER` mencatat saran untuk menunda secara manual.

Kuis kosakata memakai estimasi recall regresi logistik dengan cadangan berbasis aturan. Personalisasi memakai riwayat ulasan yang memenuhi syarat dan menyusutkan estimasi ke model populasi ketika riwayat masih terbatas. Dasbor dan `/recall` menampilkan status dan alasan penjadwalan. [Panduan aplikasi](../README.id.md) · [Bukti implementasi](IMPLEMENTATION_LOG.md)

LinUCB berjalan sebagai pratinjau dan pengamat dalam shadow mode. Jadwal tetap mengendalikan pengiriman. Dalam simulasi dengan biaya pengingat utama, LinUCB mengungguli jadwal tetap dan memperoleh reward lebih rendah daripada kebijakan selalu diam. Ukur manfaat, beban pengingat, dan kualitas bukti saat memutuskan apakah kebijakan ini layak diuji lebih lanjut. [Laporan bandit](../experiments/checkin_bandit/REPORT.md)

## Hasil riset yang tersedia

| Jalur | Bukti dan batasan |
| --- | --- |
| Router offline | Aturan, TF-IDF dengan regresi logistik, dan pengodean gabungan diuji pada keluarga skenario sintetis yang dipisahkan. Router berbasis aturan aktif di aplikasi. [Audit](../experiments/router/AUDIT.md) |
| Keputusan temporal | Statistik riwayat, regresi logistik, dan LSTM dibandingkan pada keluarga mekanisme sintetis yang dipisahkan. Hasil bergantung pada target dan beberapa kontrol mengalami pergeseran distribusi fitur. Model tetap sebagai eksperimen offline. [Laporan](../experiments/decision_model/results/REPORT.md) |
| Knowledge tracing | Pilot SLAM membandingkan statistik, regresi logistik, GRU, LSTM, dan MLP dengan pemisahan per pelajar. Manfaat urutan terbatas dan ketidakpastian masih besar. [Laporan](../experiments/knowledge_tracing/results/REPORT.md) |
| Recall dan personalisasi | Evaluasi recall memakai pemisahan per pelajar. Regresi logistik dipilih untuk kuis setelah hasil uji awal tersedia. Simulasi personalisasi memakai pelajar yang terpisah dan memprediksi setiap ulasan sebelum memakai hasilnya untuk pembaruan. [Recall](../experiments/forgetting_curve/REPORT.md) · [Personalisasi](../experiments/personalization/REPORT.md) |
| Percakapan dan ukuran model | Tolok ukur menyimpan akurasi intent, metrik slot, serta latensi. Hasil berasal dari pesan sintetis dalam bahasa Inggris, Korea, dan Vietnam serta konfigurasi perangkat yang tercatat. [Percakapan](../experiments/conversation/HELDOUT.md) · [Ukuran model](../experiments/model_size/REPORT.md) |
| PM SFT dan guru anotasi | QLoRA meningkatkan kepatuhan format pada TinyLlama, dengan keterbatasan besar pada ketepatan semantik. Phase 2A dan 2A.1 mencatat kelemahan Qwen pada kualifikasi guru dan dekomposisi. Bukti yang ada belum mendukung pemakaian sebagai pelabel otomatis. [SFT](../experiments/pm_sft/BENCHMARK.md) · [Phase 2A](../experiments/teacher_qualification/BENCHMARK.md) · [Phase 2A.1](../experiments/teacher_decomposition/BENCHMARK.md) |
| DST.1 dan DST.2A | Pelacakan dialog berbasis aturan tersedia di MVP. Baseline beku dan evaluator telah diperiksa, dan tinjauan diterima sementara. DST.2B dan DST.2C ditunda hingga setelah pengumpulan akademik. [Laporan pembekuan](PROJECT_FREEZE.md) |
| Hasil negatif offline | Router terlatih tertinggal dari aturan. Pada biaya simulasi utama, LinUCB tertinggal dari kebijakan selalu diam. Ketepatan semantik adapter PM masih rendah dan semua model guru serta varian dekomposisi gagal memenuhi kriteria. [Ringkasan penelitian](RESEARCH_SUMMARY.md) |
| Phase 2B data guru | Pilot terpisah memuat 60 kandidat tanpa label dalam 20 keluarga dan menunggu anotasi independen. Belum ada label yang disetujui maupun data siap latih. [Pilot](../experiments/dataset_acquisition/README.md) |
| SS.1 | Hidden state TinyLlama dapat diperiksa. Notebook intervensi membandingkan aktivasi dan prediksi sebelum serta sesudah satu neuron diablasikan pada satu token. Ekstraksi, probing, dan evaluasi yang lebih luas masih perlu dilakukan. [Eksperimen](../experiments/semantic_specialization/README.md) |

## Rencana setelah pengumpulan akademik

1. Selesaikan tinjauan manusia Phase 2B. Catat asal data, keputusan anotator, dan hasil adjudikasi sebelum membuat versi data baru. Pisahkan keluarga skenario pada pembagian berikutnya.
2. Uji ulang keputusan temporal dengan kontrol yang dirancang dari data pengembangan dan keluarga evaluasi baru yang disegel. Bandingkan kalibrasi, Brier, log loss, latensi, dan biaya dengan baseline sederhana.
3. Perluas SS.1 ke lebih banyak prompt dan kontrol yang telah ditetapkan. Uji apakah perubahan aktivasi atau prediksi bertahan di luar satu contoh.
4. Pertimbangkan Tiny Mamba, distilasi on-policy, atau critic bila baseline dan sasaran evaluasi mendukungnya. Integrasi iOS, uji perilaku tujuh hari dari rancangan awal, dan migrasi Rust tetap bagian dari perencanaan.

Gunakan notebook untuk meninjau hasil terdahulu. Jalankan perintah evaluasi hanya sesuai protokol setiap studi, pertahankan fingerprint dan pemisahan data, dan pilih model berdasarkan data pelatihan atau validasi sebelum membuka holdout. [Peta eksperimen dan reproduksi](../experiments/README.md)
