<img src="build_assets/facefinder.png" width="96" alt="">

# Face Finder for Windows

**This is the Windows version.** Using a Mac? Go to [Face Finder for Mac](https://github.com/krishna-kk-2207/face-finder-mac).

Face Finder finds a person in all the photos and videos on your computer, hard disks and pen drives.
Everything happens on your own computer. No photo is sent anywhere.

## Download

1. Open [**Releases**](https://github.com/krishna-kk-2207/face-finder-windows/releases/latest) and download **Face-Finder-Windows.zip** (about 330 MB).
2. Right-click the zip, choose **Extract All**, and open the "Face Finder" folder.
3. Double-click **Face Finder.exe**. The first time, Windows may say "Windows protected your PC": click **More info**, then **Run anyway**. It says this because the app is not signed with a paid certificate.

You need 64-bit Windows 10 or 11, and Chrome or Edge.

## What it can do

- Find a person from one photo, in photos and videos.
- Narrow the results in plain words, such as "black suit" or "on a stage".
- Tidy up: find duplicate photos and sort photos by topic. Only the copies you mark go to the Recycle Bin.
- Check your disks for new photos each time it opens.

The full guide is in [HOW-TO.txt](build_assets/HOW-TO.txt).

## For developers

This repository holds only the code. The AI model files (about 240 MB) are inside the download above.

1. Copy the folder `Face Finder\_internal\models` from the download into this folder, so you have `models\`.
2. Run these with Python 3.14:

```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r build_assets\requirements-windows.txt
.venv\Scripts\python facefinder.py
```

To build the app and test it:

```
.venv\Scripts\pyinstaller --noconfirm build_assets\FaceFinder.spec
copy build_assets\HOW-TO.txt "dist\Face Finder"
.venv\Scripts\python build_assets\bugtest.py
.venv\Scripts\python build_assets\selftest_portable.py
```

## Licence note

The face models (InsightFace) are for non-commercial research use only. The "describe the photo" model is OpenAI CLIP (MIT licence).
