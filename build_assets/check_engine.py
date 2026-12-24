"""Checks that this computer's face and describe models give the same numbers as the Windows laptop, where
Face Finder was tested on real photos. Uses only the public test pictures in testdata/.

    python build_assets/check_engine.py --save    on Windows: writes testdata/reference.json
    python build_assets/check_engine.py           anywhere else: compares (exit code 1 if they differ)

Both sides use the processor (a Mac has no Intel graphics chip), so the numbers should agree almost
exactly: every face fingerprint, photo fingerprint and word fingerprint must be at least 0.99 alike."""
import os
import sys
import json
import platform

import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import faces as fm   # noqa: E402
import scene         # noqa: E402

TD = os.environ.get("FF_TESTDATA") or os.path.join(ROOT, "testdata")
REF = os.path.join(TD, "reference.json")
WORDS = ["a photo of a person", "black clothes", "at the beach"]
LINE = 0.99


def load(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def measure():
    fmods = fm.FaceModels(device="CPU", threads=2)
    sm = scene.SceneModel(device="CPU", threads=2)
    out = {"made_on": f"{platform.system()} {platform.machine()}", "faces": {}, "photos": {}, "words": {}}
    for n in sorted(os.listdir(TD)):
        if not n.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = load(os.path.join(TD, n))
        out["faces"][n] = [{"box": [round(float(x), 5) for x in box], "fp": [round(float(x), 6) for x in v]}
                           for box, _, v, _ in fmods.analyze(img)]
        out["photos"][n] = [round(float(x), 6) for x in np.ravel(sm.embed_image(img))]
    for w, v in zip(WORDS, sm.embed_text(WORDS)):
        out["words"][w] = [round(float(x), 6) for x in np.ravel(v)]
    return out


def cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    now = measure()
    if "--save" in sys.argv:
        with open(REF, "w", encoding="utf-8") as f:
            json.dump(now, f)
        print("saved", REF, {k: len(v) for k, v in now.items() if isinstance(v, dict)})
        return 0
    with open(REF, encoding="utf-8") as f:
        ref = json.load(f)
    print(f"comparing {platform.system()} {platform.machine()} with {ref['made_on']}")
    bad, worst = [], 1.0
    for n, rf in ref["faces"].items():
        nf = now["faces"].get(n, [])
        if len(nf) != len(rf):
            bad.append(f"{n}: {len(nf)} faces here, {len(rf)} on Windows")
            continue
        for i, (a, b) in enumerate(zip(sorted(rf, key=lambda f: f["box"][0]), sorted(nf, key=lambda f: f["box"][0]))):
            c = cos(a["fp"], b["fp"])
            worst = min(worst, c)
            shift = max(abs(x - y) for x, y in zip(a["box"], b["box"]))
            print(f"  face {n} #{i}: alike {c:.4f}, box moved {shift:.4f} of the picture")
            if c < LINE or shift > 0.02:
                bad.append(f"{n} face {i}: alike {c:.4f}, box moved {shift:.4f}")
    for key in ("photos", "words"):
        for n, v in ref[key].items():
            c = cos(v, now[key][n])
            worst = min(worst, c)
            print(f"  {key[:-1]} {n}: alike {c:.4f}")
            if c < LINE:
                bad.append(f"{key[:-1]} {n}: alike {c:.4f}")
    print(f"least alike: {worst:.4f} (needs {LINE})")
    print("SAME AS WINDOWS" if not bad else "DIFFERENT: " + "; ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
