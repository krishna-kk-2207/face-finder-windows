"""Zips dist\\Face Finder into Face Finder.zip (one top folder 'Face Finder'), then checks every file in it."""
import os, sys, time, zipfile, hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "dist", "Face Finder")
OUT = os.path.join(ROOT, "Face Finder.zip")
tmp = OUT + ".part"
t = time.time()
n = 0
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for root, dirs, files in os.walk(SRC):
        dirs.sort()
        for name in sorted(files):
            p = os.path.join(root, name)
            arc = os.path.join("Face Finder", os.path.relpath(p, SRC))
            z.write(p, arc)
            n += 1
os.replace(tmp, OUT)
print(f"zipped {n} files in {time.time() - t:.0f}s -> {os.path.getsize(OUT) / 1e6:.0f} MB")
with zipfile.ZipFile(OUT) as z:
    bad = z.testzip()
    print("zip check:", "all files OK" if bad is None else f"BROKEN: {bad}")
    names = z.namelist()
    print("top folders:", sorted({x.split("/")[0] for x in names}))
    for must in ("Face Finder/Face Finder.exe", "Face Finder/HOW-TO.txt", "Face Finder/_internal/ui.html",
                 "Face Finder/_internal/openvino/libs/openvino_intel_gpu_plugin.dll",
                 "Face Finder/_internal/models/clip_image.bin", "Face Finder/_internal/models/clip_text.bin"):
        print(" has", must, must in names)
