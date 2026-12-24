# Customer Churn Prediction

Model machine learning yang memprediksi pelanggan telekomunikasi yang berisiko **berhenti berlangganan (churn)**, lengkap dengan penjelasan *mengapa* seorang pelanggan dinilai berisiko dan demo interaktif.

> **Demo live:** https://chrisimana-customer-churn-prediction.streamlit.app/

---

## Proyek ini tentang apa?

Perusahaan berlangganan kehilangan pendapatan setiap kali pelanggan pergi, dan mempertahankan pelanggan lama umumnya lebih murah daripada mencari pelanggan baru. Tim retensi tidak mungkin menghubungi semua pelanggan, jadi mereka perlu tahu **siapa yang paling berisiko**.

Proyek ini menjawab tiga pertanyaan:

1. **Siapa** yang kemungkinan besar akan churn? -> model klasifikasi yang memberi skor risiko per pelanggan.
2. **Mengapa** mereka berisiko? -> interpretasi model dengan SHAP.
3. **Apa yang sebaiknya dilakukan?** -> threshold keputusan berbasis biaya bisnis, segmentasi risiko, dan rekomendasi tindakan.

## Mengapa pendekatannya begini?

| Keputusan | Alasan |
|---|---|
| **PR-AUC sebagai metrik utama**, bukan akurasi | Hanya ±27% pelanggan yang churn. Model yang selalu menjawab "tidak churn" sudah mencapai akurasi ±73% tetapi tidak berguna. |
| **Pipeline scikit-learn** dan split berstrata | Scaling, encoding, dan SMOTE hanya belajar dari data training, sehingga performa yang dilaporkan tidak terlalu optimistis (tanpa *data leakage*). |
| **Membandingkan 4 model** dari yang paling sederhana | Model kompleks hanya dipakai bila memberi peningkatan nyata. Pada data ini Logistic Regression hampir setara XGBoost. |
| **Pembobotan kelas** dibanding SMOTE | Hasilnya setara, tanpa harus membuat data sintetis. |
| **Threshold dari biaya bisnis**, bukan 0,5 | Kehilangan pelanggan dan biaya menghubungi pelanggan tidak sama mahal; threshold optimal bergantung pada keduanya. |
| **SHAP** | Tim bisnis perlu alasan di balik skor agar bisa menindaklanjutinya, dan untuk memeriksa bahwa model tidak memakai pola yang janggal. |
| **Analisis sensitivitas** | Keuntungan program retensi bergantung pada asumsi yang tidak ada di data (biaya penawaran, tingkat keberhasilan retensi), jadi diuji rentangnya. |

## Data

*Telco Customer Churn*, dataset sampel dari IBM: 7.043 pelanggan, 21 kolom (profil, layanan, kontrak, tagihan, dan status churn). Sebanyak 26,5% pelanggan churn. Data diunduh otomatis oleh notebook dari repositori GitHub IBM, sehingga tidak disertakan di repositori ini.

## Hasil

Dievaluasi pada test set (1.409 pelanggan) yang tidak dipakai untuk pemilihan model maupun threshold:

| Metrik | Nilai |
|---|---|
| ROC-AUC | **0,849** |
| PR-AUC (acuan acak = 0,265) | **0,664** |
| Recall @ threshold 0,60 | **71,7%** (268 dari 374 churner terdeteksi) |
| Precision @ threshold 0,60 | **56,8%** |

Model akhir: XGBoost hasil tuning Optuna (30 trial, objektif PR-AUC) dengan `scale_pos_weight`.

![Evaluasi model](images/evaluation.png)

### Faktor yang paling memengaruhi churn

![SHAP summary](images/shap_summary.png)

- **Kontrak bulanan** adalah pendorong terkuat (churn rate 43%, versus 11% pada kontrak satu tahun dan 3% pada dua tahun).
- **Masa berlangganan pendek**, terutama di sekitar satu tahun pertama.
- **Tanpa OnlineSecurity/TechSupport**, **internet fiber optic**, dan **pembayaran electronic check** masing-masing menaikkan risiko.

### Dampak bisnis (ilustratif)

Dengan asumsi biaya ilustratif, menghubungi pelanggan berdasarkan skor model menekan total biaya sekitar **9%** dibanding tanpa intervensi, sedangkan menghubungi semua pelanggan justru merugi. Analisis sensitivitas menunjukkan hasil ini sangat bergantung pada tingkat keberhasilan retensi dan biaya penawaran:

![Sensitivitas](images/sensitivity.png)

## Aplikasi demo

Aplikasi Streamlit menerima profil pelanggan, lalu menampilkan skor risiko, keputusan (berisiko tinggi atau rendah), dan faktor yang paling memengaruhi skor tersebut. Tersedia dua contoh pelanggan untuk dicoba langsung.

## Struktur repositori

```
.
├── Customer_Churn_Prediction.ipynb   # analisis lengkap: EDA -> model -> SHAP -> rekomendasi
├── app.py                            # aplikasi demo Streamlit
├── features.py                       # feature engineering (dipakai notebook dan aplikasi)
├── requirements.txt                  # dependensi aplikasi (versi disematkan)
├── models/
│   ├── churn_pipeline.joblib         # pipeline terlatih (preprocessing + model)
│   └── meta.json                     # threshold, skema input, metrik test
└── images/                           # gambar untuk README
```

## Keterbatasan

- Data sampel (fiktif) dalam satu potret waktu: tidak ada dimensi waktu, sehingga model tidak memprediksi *kapan* pelanggan churn.
- Asumsi biaya bersifat ilustratif, jadi angka penghematan bukan klaim keuangan.
- Skor model belum terkalibrasi (akibat pembobotan kelas), sehingga cocok untuk pemeringkatan, bukan sebagai probabilitas sebenarnya.
- Hubungan yang ditemukan adalah asosiasi, bukan sebab-akibat; rekomendasi perlu divalidasi lewat A/B test.
- Model memakai `gender` dan `SeniorCitizen`; pada penerapan nyata aspek *fairness* perlu ditinjau.

## Kredit

Dataset: IBM, *Telco Customer Churn* (dataset sampel). Library: scikit-learn, XGBoost, LightGBM, imbalanced-learn, Optuna, SHAP, Streamlit.

## Lisensi

Kode pada repositori ini berlisensi [MIT](LICENSE.md). Model dilatih sendiri dalam proyek ini, tetapi pemakaiannya tetap mengikuti ketentuan sumber data yang digunakan.
