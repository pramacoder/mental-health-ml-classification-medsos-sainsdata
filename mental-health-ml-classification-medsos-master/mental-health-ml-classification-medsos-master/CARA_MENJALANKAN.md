# Cara Menjalankan Program Hingga Semua Model Tersedia pada Streamlit

## ✅ Status Model

Semua model sudah tersedia dan siap digunakan:

### Model Klasifikasi (untuk `streamlit_app.py`):

- ✅ `models/pipeline.joblib` - Model klasifikasi mental health
- ✅ `models/label_mapping.json` - Mapping label untuk klasifikasi

### Model Regresi (untuk `streamlit_app_regression.py`):

- ✅ `models/knn_k-nearest_neighbors_regressor.joblib` - Model KNN
- ✅ `models/linear_linear_regression.joblib` - Model Linear Regression
- ✅ `models/random_forest_random_forest_regressor.joblib` - Model Random Forest

## 🚀 Cara Menjalankan Aplikasi Streamlit

### Metode 1: Menggunakan Script Python (Direkomendasikan)

#### Aplikasi Regresi (Happiness Index Prediction):

```bash
python run_streamlit.py --type regression
```

#### Aplikasi Klasifikasi (Mental Health Classification):

```bash
python run_streamlit.py --type classification
```

### Metode 2: Menggunakan Command Langsung

#### Aplikasi Regresi:

```bash
streamlit run app/streamlit_app_regression.py
```

#### Aplikasi Klasifikasi:

```bash
streamlit run app/streamlit_app.py
```

### Metode 3: Menggunakan Batch Script (Windows)

Jalankan file `run_all_streamlit.bat`:

```bash
run_all_streamlit.bat
```

Kemudian pilih aplikasi yang ingin dijalankan.

### Metode 4: Menggunakan Shell Script (Linux/Mac)

Jalankan file `run_all_streamlit.sh`:

```bash
chmod +x run_all_streamlit.sh
./run_all_streamlit.sh
```

Kemudian pilih aplikasi yang ingin dijalankan.

## 📋 Prasyarat

### 1. Install Dependencies

Pastikan semua package sudah terinstall:

```bash
pip install -r requirements.txt
```

### 2. Verifikasi Model

Jalankan script untuk memverifikasi semua model:

```bash
python check_models.py
```

Output yang diharapkan:

```
============================================================
PEMERIKSAAN MODEL
============================================================

1. Model Klasifikasi (untuk streamlit_app.py):
   pipeline.joblib: [OK] ADA
   label_mapping.json: [OK] ADA

2. Model Regresi (untuk streamlit_app_regression.py):
   KNN: [OK] ADA
   Linear Regression: [OK] ADA
   Random Forest: [OK] ADA

3. Validasi Model:
   [OK] Semua model dapat dimuat
```

## 🎯 Menggunakan Aplikasi

### Aplikasi Regresi (Happiness Index Prediction)

1. **Buka aplikasi** di browser (otomatis terbuka di http://localhost:8501)
2. **Pilih model** di sidebar (KNN, Linear Regression, atau Random Forest)
3. **Klik "Load Model"** untuk memuat model yang dipilih
4. **Isi form** dengan data:
   - Age
   - Daily Screen Time (jam)
   - Sleep Quality (1-10)
   - Stress Level (1-10)
   - Days Without Social Media
   - Exercise Frequency (per minggu)
   - Gender
   - Social Media Platform
5. **Klik "Predict Happiness Index"** untuk mendapatkan prediksi
6. **Lihat hasil**:
   - Predicted Happiness Index (skor 0-10)
   - Happiness Score Gauge
   - Feature Impact Analysis

### Aplikasi Klasifikasi (Mental Health Classification)

1. **Buka aplikasi** di browser (otomatis terbuka di http://localhost:8501)
2. **Klik "Load Model"** di sidebar
3. **Isi form** dengan data:
   - Age
   - Daily Screen Time (jam)
   - Sleep Quality (1-10)
   - Stress Level (1-10)
   - Days Without Social Media
   - Exercise Frequency (per minggu)
   - Happiness Index (1-10)
   - Gender
   - Social Media Platform
4. **Klik "Predict Mental Health Status"** untuk mendapatkan prediksi
5. **Lihat hasil**:
   - Predicted Status
   - Confidence Score
   - Probability Distribution
   - Feature Importance

## 🔧 Troubleshooting

### Error: "Model not found"

**Solusi**:

1. Pastikan semua model ada di folder `models/`
2. Jalankan `python check_models.py` untuk verifikasi
3. Jika model tidak ada, jalankan training:

   ```bash
   # Untuk model regresi
   python main.py

   # Untuk model klasifikasi
   python src/train.py
   ```

### Error: "Module not found"

**Solusi**: Install dependencies

```bash
pip install -r requirements.txt
```

### Port sudah digunakan

**Solusi**: Gunakan port lain

```bash
streamlit run app/streamlit_app_regression.py --server.port 8502
```

### Model tidak bisa di-load

**Solusi**:

1. Pastikan file model ada di folder `models/`
2. Cek nama file model sesuai dengan yang dicari aplikasi
3. Jika perlu, jalankan training ulang

## 📊 Model yang Tersedia

### Model Regresi:

- **K-Nearest Neighbors (kNN)**: Model terbaik (RMSE: 0.92, R²: 0.64)
- **Linear Regression**: Model sederhana (RMSE: 0.96, R²: 0.61)
- **Random Forest**: Model ensemble (RMSE: 1.01, R²: 0.57)

### Model Klasifikasi:

- **Random Forest Classifier**: Model klasifikasi untuk mental health status

## 💡 Tips

1. **Gunakan model kNN** untuk hasil regresi terbaik
2. **Pastikan semua field diisi** dengan benar
3. **Skor happiness** diinterpretasikan sebagai:
   - **8-10**: Very High Happiness
   - **6-8**: High Happiness
   - **4-6**: Moderate Happiness
   - **0-4**: Low Happiness
4. **Untuk klasifikasi**, confidence score menunjukkan seberapa yakin model dengan prediksinya

## ⚠️ Disclaimer

Aplikasi ini untuk tujuan edukasi dan penelitian. Prediksi tidak boleh digunakan sebagai pengganti diagnosis atau perawatan kesehatan mental profesional.

## 📝 Catatan

- Semua model sudah tersedia dan dapat digunakan langsung
- Tidak perlu menjalankan training lagi kecuali ingin membuat model baru
- Aplikasi akan otomatis memuat model saat tombol "Load Model" diklik
- Untuk menjalankan kedua aplikasi sekaligus, gunakan terminal terpisah dengan port berbeda
