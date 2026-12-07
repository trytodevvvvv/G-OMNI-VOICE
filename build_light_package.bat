@echo off
set TARGET=..\OmniVoice_Light_Package
echo ==============================================
echo BUILDING OMNIVOICE LIGHTWEIGHT PACKAGE
echo ==============================================

echo [1/4] Creating %TARGET% directory...
mkdir %TARGET% 2>nul
mkdir %TARGET%\user_data 2>nul

echo [2/4] Copying core source code and AI models...
xcopy /E /I /Y "omnivoice" "%TARGET%\omnivoice" >nul
xcopy /E /I /Y "local_model" "%TARGET%\local_model" >nul
xcopy /E /I /Y "user_data" "%TARGET%\user_data" >nul
xcopy /E /I /Y "colab" "%TARGET%\colab" >nul
copy /Y "omnivoice_desktop.py" "%TARGET%\" >nul
copy /Y "pyproject.toml" "%TARGET%\" >nul
copy /Y "README.md" "%TARGET%\" >nul

echo [3/4] Generating auto-install.bat and run.bat...
(
echo @echo off
echo echo =======================================================
echo echo OmniVoice - Automatic Installation
echo echo =======================================================
echo echo Checking Python installation...
echo python --version ^>nul 2^>^&1
echo IF %%ERRORLEVEL%% NEQ 0 ^(
echo     echo [ERROR] Python is not installed or not in PATH! 
echo     echo Please install Python 3.10 or newer from python.org, and make sure to check "Add Python to PATH".
echo     pause
echo     exit /b
echo ^)
echo echo Creating virtual environment ^(venv^)...
echo python -m venv venv
echo echo Activating virtual environment...
echo call venv\Scripts\activate.bat
echo echo Upgrading pip...
echo python -m pip install --upgrade pip
echo echo Installing PyTorch with CUDA support...
echo pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
echo echo Installing OmniVoice dependencies...
echo pip install -e .
echo pip install PySide6 soundfile requests
echo echo =======================================================
echo echo Installation Completed Successfully!
echo echo You can now double-click run.bat to start the application.
echo echo =======================================================
echo pause
) > "%TARGET%\install.bat"

(
echo @echo off
echo echo Starting OmniVoice Desktop...
echo IF NOT EXIST "venv\Scripts\activate.bat" ^(
echo     echo [ERROR] Virtual environment not found!
echo     echo Please run install.bat first to set up the environment and download libraries.
echo     pause
echo     exit /b
echo ^)
echo call venv\Scripts\activate.bat
echo python omnivoice_desktop.py
echo pause
) > "%TARGET%\run.bat"

echo [4/4] Cleaning up personal voice files for fresh package...
del /Q /S "%TARGET%\user_data\omnivoice\voices\*.pt" 2>nul
del /Q /S "%TARGET%\user_data\omnivoice\voices\*.wav" 2>nul

echo ==============================================
echo DONE! The lightweight package is ready at:
echo %TARGET%
echo ==============================================
pause
