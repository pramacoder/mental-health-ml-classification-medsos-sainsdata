@echo off
echo ============================================================
echo MENJALANKAN APLIKASI STREAMLIT
echo ============================================================
echo.
echo Pilih aplikasi yang ingin dijalankan:
echo 1. Klasifikasi Mental Health (streamlit_app.py)
echo 2. Regresi Happiness Index (streamlit_app_regression.py)
echo 3. Keluar
echo.
set /p choice="Masukkan pilihan (1-3): "

if "%choice%"=="1" (
    echo.
    echo Menjalankan aplikasi Klasifikasi...
    streamlit run app\streamlit_app.py
) else if "%choice%"=="2" (
    echo.
    echo Menjalankan aplikasi Regresi...
    streamlit run app\streamlit_app_regression.py
) else if "%choice%"=="3" (
    exit
) else (
    echo Pilihan tidak valid!
    pause
)

