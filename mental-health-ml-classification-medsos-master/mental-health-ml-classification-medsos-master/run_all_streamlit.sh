#!/bin/bash

echo "============================================================"
echo "MENJALANKAN APLIKASI STREAMLIT"
echo "============================================================"
echo ""
echo "Pilih aplikasi yang ingin dijalankan:"
echo "1. Klasifikasi Mental Health (streamlit_app.py)"
echo "2. Regresi Happiness Index (streamlit_app_regression.py)"
echo "3. Keluar"
echo ""
read -p "Masukkan pilihan (1-3): " choice

case $choice in
    1)
        echo ""
        echo "Menjalankan aplikasi Klasifikasi..."
        streamlit run app/streamlit_app.py
        ;;
    2)
        echo ""
        echo "Menjalankan aplikasi Regresi..."
        streamlit run app/streamlit_app_regression.py
        ;;
    3)
        exit
        ;;
    *)
        echo "Pilihan tidak valid!"
        exit 1
        ;;
esac

