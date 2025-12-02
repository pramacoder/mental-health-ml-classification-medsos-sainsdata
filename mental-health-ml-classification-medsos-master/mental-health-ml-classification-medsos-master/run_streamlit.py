"""
Script untuk menjalankan aplikasi Streamlit
Mendukung kedua aplikasi: klasifikasi dan regresi
"""
import subprocess
import sys
import os
from pathlib import Path

def check_streamlit_installed():
    """Memeriksa apakah streamlit sudah terinstall"""
    try:
        import streamlit
        print(f"[OK] Streamlit sudah terinstall (versi {streamlit.__version__})")
        return True
    except ImportError:
        print("[X] Streamlit belum terinstall")
        print("   Install dengan: pip install streamlit")
        return False

def run_app(app_type='regression'):
    """
    Menjalankan aplikasi Streamlit
    
    Args:
        app_type: 'classification' atau 'regression'
    """
    if not check_streamlit_installed():
        return
    
    if app_type == 'classification':
        app_path = Path('app') / 'streamlit_app.py'
        print("\n" + "="*60)
        print("MENJALANKAN APLIKASI KLASIFIKASI MENTAL HEALTH")
        print("="*60)
    elif app_type == 'regression':
        app_path = Path('app') / 'streamlit_app_regression.py'
        print("\n" + "="*60)
        print("MENJALANKAN APLIKASI REGRESI HAPPINESS INDEX")
        print("="*60)
    else:
        print(f"[X] Tipe aplikasi tidak valid: {app_type}")
        print("   Gunakan 'classification' atau 'regression'")
        return
    
    if not app_path.exists():
        print(f"[X] File aplikasi tidak ditemukan: {app_path}")
        return
    
    print(f"\n[INFO] Menjalankan: {app_path}")
    print("[INFO] Aplikasi akan terbuka di browser di http://localhost:8501")
    print("[INFO] Tekan Ctrl+C untuk menghentikan aplikasi\n")
    
    try:
        # Jalankan streamlit
        subprocess.run([
            sys.executable, 
            '-m', 
            'streamlit', 
            'run', 
            str(app_path)
        ])
    except KeyboardInterrupt:
        print("\n\n[INFO] Aplikasi dihentikan oleh user")
    except Exception as e:
        print(f"\n[X] Error menjalankan aplikasi: {e}")

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Menjalankan aplikasi Streamlit untuk Mental Health Prediction"
    )
    parser.add_argument(
        '--type',
        choices=['classification', 'regression', 'both'],
        default='regression',
        help='Tipe aplikasi yang akan dijalankan (default: regression)'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=8501,
        help='Port untuk menjalankan aplikasi (default: 8501)'
    )
    
    args = parser.parse_args()
    
    if args.type == 'both':
        print("[INFO] Untuk menjalankan kedua aplikasi, jalankan di terminal terpisah")
        print("   Terminal 1: python run_streamlit.py --type classification")
        print("   Terminal 2: python run_streamlit.py --type regression --port 8502")
        return
    
    run_app(args.type)

if __name__ == "__main__":
    main()

