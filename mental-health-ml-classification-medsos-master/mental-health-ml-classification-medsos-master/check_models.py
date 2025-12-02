"""Script untuk memeriksa ketersediaan semua model"""
import joblib
import json
from pathlib import Path

models_dir = Path('models')

print("=" * 60)
print("PEMERIKSAAN MODEL")
print("=" * 60)

# Model klasifikasi
print("\n1. Model Klasifikasi (untuk streamlit_app.py):")
pipeline_path = models_dir / "pipeline.joblib"
label_mapping_path = models_dir / "label_mapping.json"

print(f"   pipeline.joblib: {'[OK] ADA' if pipeline_path.exists() else '[X] TIDAK ADA'}")
print(f"   label_mapping.json: {'[OK] ADA' if label_mapping_path.exists() else '[X] TIDAK ADA'}")

# Model regresi
print("\n2. Model Regresi (untuk streamlit_app_regression.py):")
knn_models = list(models_dir.glob("*knn*.joblib"))
linear_models = list(models_dir.glob("*linear*.joblib"))
rf_models = list(models_dir.glob("*random*.joblib"))

print(f"   KNN: {'[OK] ADA' if knn_models else '[X] TIDAK ADA'}")
if knn_models:
    for m in knn_models:
        print(f"      - {m.name}")

print(f"   Linear Regression: {'[OK] ADA' if linear_models else '[X] TIDAK ADA'}")
if linear_models:
    for m in linear_models:
        print(f"      - {m.name}")

print(f"   Random Forest: {'[OK] ADA' if rf_models else '[X] TIDAK ADA'}")
if rf_models:
    for m in rf_models:
        print(f"      - {m.name}")

# Validasi model
print("\n3. Validasi Model:")
try:
    if pipeline_path.exists():
        model = joblib.load(pipeline_path)
        print("   [OK] pipeline.joblib dapat dimuat")
    else:
        print("   [X] pipeline.joblib tidak ditemukan")
except Exception as e:
    print(f"   [X] Error memuat pipeline.joblib: {e}")

try:
    if label_mapping_path.exists():
        with open(label_mapping_path, 'r') as f:
            mapping = json.load(f)
        print(f"   [OK] label_mapping.json dapat dimuat ({len(mapping)} kelas)")
    else:
        print("   [X] label_mapping.json tidak ditemukan")
except Exception as e:
    print(f"   [X] Error memuat label_mapping.json: {e}")

for model_file in knn_models + linear_models + rf_models:
    try:
        model = joblib.load(model_file)
        print(f"   [OK] {model_file.name} dapat dimuat")
    except Exception as e:
        print(f"   [X] Error memuat {model_file.name}: {e}")

print("\n" + "=" * 60)
print("KESIMPULAN:")
all_ok = (
    pipeline_path.exists() and 
    label_mapping_path.exists() and 
    len(knn_models) > 0 and 
    len(linear_models) > 0 and 
    len(rf_models) > 0
)

if all_ok:
    print("[OK] Semua model tersedia dan siap digunakan!")
    print("\nJalankan aplikasi dengan:")
    print("  - Regresi: python run_streamlit.py --type regression")
    print("  - Klasifikasi: python run_streamlit.py --type classification")
else:
    print("[X] Beberapa model tidak ditemukan!")
    print("   Jalankan training untuk membuat model yang hilang:")
    print("  - python main.py (untuk model regresi)")
    print("  - python src/train.py (untuk model klasifikasi)")
print("=" * 60)

