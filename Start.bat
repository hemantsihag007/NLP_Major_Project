@echo off
cd /d "%~dp0"
if not exist env\Scripts\python.exe (
 py -3.11 -m venv env || goto fail
)
if not exist env\ready.txt (
 env\Scripts\python -m pip install -r requirements.txt || goto fail
 env\Scripts\python -m nltk.downloader wordnet
 echo installed>env\ready.txt
)
env\Scripts\python -m streamlit run app.py
:fail
pause
