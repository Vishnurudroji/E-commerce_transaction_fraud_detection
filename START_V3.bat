@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-v3\Scripts\python.exe" (
    py -3.12 -m venv .venv-v3 || goto fail
)
set "PY=.venv-v3\Scripts\python.exe"
if not exist ".venv-v3\ready-v3" (
    "%PY%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu || goto fail
    "%PY%" -m pip install -r requirements-v3.txt || goto fail
    echo installed > ".venv-v3\ready-v3"
)
set "ENABLE_DEMO_ACCOUNTS=true"
set "FRAUDSHIELD_CONFIG=development"
set "FRAUDSHIELD_DATABASE_URL=sqlite:///v3-local-demo.db"
for /f %%K in ('.venv-v3\Scripts\python.exe -c "import secrets;print(secrets.token_hex(32))"') do set "FRAUDSHIELD_SECRET_KEY=%%K"
echo Local demo at http://127.0.0.1:5000/login
echo Admin email admin@fraudshield.demo  Password DemoAdmin@123
"%PY%" -c "from app import create_app; create_app().run(host='127.0.0.1',port=5000,debug=False)"
pause
exit /b
:fail
echo Check that Python 3.12 x64 and an internet connection are available.
pause
exit /b 1
