# Build the standalone Windows app "VideoHR Live" (one folder, no Python needed on the target PC).
#   .venv\Scripts\activate
#   pip install pyinstaller
#   .\build_live.ps1
# Result: dist\VideoHR Live\VideoHR Live.exe  (zip the whole folder to share it)
# Sessions are saved to %USERPROFILE%\Documents\VideoHR\output. ffmpeg on PATH is only needed
# for H.264 recordings (otherwise recordings fall back to MPEG-4 Part 2).

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"

# 1. Models (downloaded on first use in dev) and the app icon
& $py -c "from vhr.face import ensure_models; ensure_models()"
& $py -c @"
import sys
from PySide6.QtWidgets import QApplication
app = QApplication(sys.argv)
import live_app
live_app.app_icon().pixmap(256, 256).save('build/videohr_live.png')
from PIL import Image
Image.open('build/videohr_live.png').save('build/videohr_live.ico', sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])
"@

# 2. Freeze
& $py -m PyInstaller --noconfirm --clean --windowed --name "VideoHR Live" `
    --icon build\videohr_live.ico `
    --collect-all mediapipe `
    --hidden-import pygrabber.dshow_graph `
    --collect-all sounddevice --collect-data _sounddevice_data `
    --exclude-module gradio --exclude-module yt_dlp --exclude-module tkinter `
    --exclude-module pytest --exclude-module IPython --exclude-module pandas `
    live_app.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

# 3. Models next to the exe (vhr.config looks there when frozen)
New-Item -ItemType Directory -Force "dist\VideoHR Live\models" | Out-Null
Copy-Item models\face_landmarker.task, models\face_detection_yunet_2023mar.onnx "dist\VideoHR Live\models\"
Write-Host "Built: dist\VideoHR Live\VideoHR Live.exe"
