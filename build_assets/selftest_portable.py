"""End-to-end test of the BUILT app on any computer (Mac or Windows), using only the public test pictures
in testdata/ (never anyone's own photos), so it can run on GitHub's Mac.

    python build_assets/selftest_portable.py

testdata/ needs a1.jpg (person A, the photo searched with), optionally a2.jpg (another photo of A) and
b1.jpg (someone else). From these it makes a test folder: copies turned, shrunk, darkened, mirrored, saved
as HEIC and PNG, a group picture, a picture with no face, a nested folder, a name with accents, and a short
video where A appears after 4 seconds.

Checks: the page and its locks, scan with 0 errors, every copy of A found (score >= 0.52) and B not,
the video found, HEIC shown, describe scores every photo, the disks list has this computer, closes cleanly,
the check on reopening runs by itself and finds nothing new, 0 problems in the log.
On a Mac it also starts the real Dock app and closes it from its Quit command.
Exit code 0 = all passed. Set FF_APP to test another copy and FF_TESTDATA for another picture folder."""
import os
import sys
import json
import time
import shutil
import sqlite3
import tempfile
import subprocess
import urllib.request
import urllib.error

import numpy as np
import cv2
from PIL import Image, ImageEnhance

MAC = sys.platform == "darwin"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TD = os.environ.get("FF_TESTDATA") or os.path.join(ROOT, "testdata")
if MAC:
    BUNDLE = os.environ.get("FF_APP") or os.path.join(ROOT, "dist", "Face Finder.app")
    EXE = os.path.join(BUNDLE, "Contents", "MacOS", "Face Finder")
else:
    BUNDLE = None
    EXE = os.environ.get("FF_APP") or os.path.join(ROOT, "dist", "Face Finder", "Face Finder.exe")
SCR = os.path.join(tempfile.gettempdir(), "FaceFinder-portable-test")
PH = os.path.join(SCR, "photos")
LIKELY = 0.52
fails, notes = [], []


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    if not ok:
        fails.append(what)
    return ok


def find(stem):
    for ext in (".jpg", ".jpeg", ".png"):
        p = os.path.join(TD, stem + ext)
        if os.path.exists(p):
            return p
    return None


# ------------------------------------------------------------------ the test folder
A1, A2, B1 = find("a1"), find("a2"), find("b1")
if not A1:
    print("testdata has no a1.jpg: nothing to test with"); sys.exit(2)
shutil.rmtree(SCR, ignore_errors=True)
os.makedirs(os.path.join(PH, "trip", "day two"))
a = Image.open(A1).convert("RGB")
want_a, want_not = [], []


def put(im, name, **kw):
    im.save(os.path.join(PH, name), **kw)
    return name


want_a.append(put(a, "a_original.jpg", quality=92))
want_a.append(put(a.transpose(Image.FLIP_LEFT_RIGHT), "a_mirrored.jpg", quality=92))
want_a.append(put(a.resize((max(1, a.width * 2 // 5), max(1, a.height * 2 // 5)), Image.LANCZOS), "a_small.jpg", quality=90))
want_a.append(put(a.rotate(10, resample=Image.BICUBIC, expand=True, fillcolor=(128, 128, 128)), "a_turned.jpg", quality=90))
want_a.append(put(ImageEnhance.Brightness(a).enhance(0.55), "a_dark.jpg", quality=90))
want_a.append(put(a, "a_png.png"))
want_a.append(put(a, os.path.join("trip", "day two", "a_nested.jpg"), quality=90).rsplit(os.sep, 1)[-1])
want_a.append(put(a, "Café Ünïcode.jpg", quality=90))
put(a, "a_copy.jpg", quality=92)        # same bytes as a_original.jpg: Tidy up must call it a copy, then bins it
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    want_a.append(put(a, "a_heic.heic", quality=80))
except Exception as e:
    notes.append(f"HEIC copy not made ({e})")
if A2:
    shutil.copy(A2, os.path.join(PH, "a_second_photo" + os.path.splitext(A2)[1]))
b = Image.open(B1).convert("RGB") if B1 else None
if b is not None:
    want_not.append(put(b, "b_only.jpg", quality=92))
    want_not.append(put(b.transpose(Image.FLIP_LEFT_RIGHT), "b_mirrored.jpg", quality=92))
rng = np.random.default_rng(7)
noise = Image.fromarray(rng.integers(0, 255, (600, 800, 3), dtype=np.uint8))
put(noise, "no_face.jpg", quality=85)
want_not.append("no_face.jpg")


def fit(im, h):
    return im.resize((max(1, im.width * h // im.height), h), Image.LANCZOS)


other = b if b is not None else noise
group = Image.new("RGB", (fit(a, 600).width + fit(other, 600).width, 600), (240, 240, 240))
group.paste(fit(other, 600), (0, 0))
group.paste(fit(a, 600), (fit(other, 600).width, 0))
want_a.append(put(group, "a_in_a_group.jpg", quality=90))

# 8 s video: someone else (or nothing) for 4 s, then A for 4 s
S = 640


def frame(im):
    im = im.copy()
    im.thumbnail((S, S))
    c = Image.new("RGB", (S, S), (20, 20, 20))
    c.paste(im, ((S - im.width) // 2, (S - im.height) // 2))
    return cv2.cvtColor(np.asarray(c), cv2.COLOR_RGB2BGR)


vid = os.path.join(PH, "clip.mp4")
vw = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 15, (S, S))
for i in range(120):
    vw.write(frame(other if i < 60 else a))
vw.release()
if check(os.path.exists(vid) and os.path.getsize(vid) > 10_000, "test video made"):
    want_a.append("clip.mp4")
# Face Finder skips tiny files on purpose (icons and app pictures): under 12 KB for photos, 100 KB for videos
tiny = []
for dp, _, fs in os.walk(PH):
    for n in fs:
        lim = 100 * 1024 if n.endswith(".mp4") else 12 * 1024
        if os.path.getsize(os.path.join(dp, n)) < lim:
            tiny.append(n)
want_a = [n for n in want_a if n not in tiny]
want_not = [n for n in want_not if n not in tiny]
files_made = sum(len(f) for _, _, f in os.walk(PH)) - len(tiny)
if tiny:
    notes.append(f"{len(tiny)} tiny file(s) left out on purpose: {', '.join(tiny)}")
print(f"test folder: {files_made} files ({'with' if B1 else 'without'} a second person, "
      f"{'with' if A2 else 'without'} a second photo of A)", flush=True)

# ------------------------------------------------------------------ talking to the app
BASE, H = None, {}


def call(path, body=None, headers=None, parse=True, raw=None, extra=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    hd = dict(H if headers is None else headers)
    hd.update(extra or {})
    if data is not None:
        hd["Content-Type"] = "application/octet-stream" if raw is not None else "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=hd, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            body = r.read()
            return r.status, (json.loads(body) if parse else body)
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:300]


def start(data_dir, dock=False, fresh=True):
    global BASE, H
    if fresh:
        shutil.rmtree(data_dir, ignore_errors=True)
    env = dict(os.environ, FACEFINDER_DATA=data_dir)
    env.pop("FACEFINDER_NO_DOCK", None)
    if not dock:
        env["FACEFINDER_NO_DOCK"] = "1"
    rt = os.path.join(data_dir, "runtime.json")
    t0 = time.time()
    p = subprocess.Popen([EXE, "--no-browser"], env=env)
    info = None
    while info is None:
        if p.poll() is not None:
            print("  app stopped by itself, code", p.returncode); return None, None, 0
        if time.time() - t0 > 120:
            print("  app did not start in 120 s"); p.kill(); return None, None, 0
        try:
            with open(rt) as f:
                info = json.load(f)
        except Exception:
            time.sleep(0.2)
    BASE = f"http://127.0.0.1:{info['port']}"
    H = {"Cookie": f"ff{info['port']}={info['token']}", "X-FF": "1"}
    return p, rt, time.time() - t0


def wait_closed(p, rt, what, secs=45):
    t = time.time()
    try:
        p.wait(secs)
        check(True, f"{what}: closed in {time.time() - t:.1f} s (code {p.returncode})")
        check(not os.path.exists(rt), f"{what}: tidied up after itself")
    except subprocess.TimeoutExpired:
        check(False, f"{what}: did not close in {secs} s")
        p.kill()


DATA = os.path.join(SCR, "data")
print("1. start", flush=True)
p, rt, took = start(DATA)
if not check(p is not None, f"started ({took:.1f} s)"):
    sys.exit(1)
s, page = call("/", parse=False)
check(s == 200 and b"<title>" in page, "page loads")
check(call("/api/status", headers={})[0] == 403, "locked without the key")
check(call("/api/people/add", body={}, headers={"Cookie": H["Cookie"]})[0] == 403, "changes locked without the second key")
st = call("/api/status")[1]
check(st.get("platform") == ("mac" if MAC else "windows"), f"knows it is on {st.get('platform')}")
check(bool(st.get("packaged")), "is the built app")
laptop = [d for d in st.get("drives", []) if d.get("kind") == "laptop"]
check(len(laptop) == 1, f"disks list has this computer ({laptop[0]['root'] if laptop else 'none'}, "
                        f"{len(st.get('drives', []))} disk(s) in all)")
for _ in range(150):
    if call("/api/status")[1].get("ready"):
        break
    time.sleep(0.2)

print("2. add person A", flush=True)
with open(A1, "rb") as f:
    s, ph = call("/api/photo", raw=f.read())
check(s == 200 and len(ph.get("faces", [])) >= 1, f"face found in a1 ({len(ph.get('faces', [])) if isinstance(ph, dict) else ph})")
s, add = call("/api/people/add", {"photo": ph.get("photo"), "face": 0, "name": "Person A", "sign": 1})
pid = None
if isinstance(add, dict):
    pid = add["person"].get("id") if isinstance(add.get("person"), dict) else add.get("person")
    if pid is None and add.get("people"):
        pid = add["people"][0]["id"]
check(s == 200 and pid is not None, "person saved")

print("3. scan the test folder", flush=True)
t = time.time()
s, r = call("/api/scan", {"folder": PH, "kinds": ["photo", "video"]})
check(s == 200 and not (isinstance(r, dict) and r.get("error")), f"scan started {r}")
sc = {}
while time.time() - t < 900:
    time.sleep(1)
    sc = call("/api/status")[1].get("scan") or {}
    if not sc.get("active"):
        break
print(f"  scan: {sc.get('phase')} in {time.time() - t:.0f} s, files {sc.get('done')}, photos {sc.get('photos')}, "
      f"videos {sc.get('videos')}, faces {sc.get('faces')}, errors {sc.get('errors')}, engine {sc.get('device')}")
check(sc.get("done") == files_made, f"every file looked at ({sc.get('done')} of {files_made})")
for n in tiny:
    check(n not in {i["name"] for i in (call("/api/search", {"people": [pid], "mode": "any", "kinds": ["photo", "video"]})[1].get("items") or [])},
          f"tiny {n} skipped as designed")
check(sc.get("errors") == 0, f"no files failed ({sc.get('errors')})")

print("4. search", flush=True)
s, res = call("/api/search", {"people": [pid], "mode": "any", "kinds": ["photo", "video"]})
items = res.get("items", []) if isinstance(res, dict) else []
got = {i["name"]: i for i in items}
for n in want_a:
    sc_ = got.get(n, {}).get("score", 0)
    check(sc_ >= LIKELY, f"found {n} (score {sc_:.3f})")
for n in want_not:
    sc_ = got.get(n, {}).get("score", 0)
    check(sc_ < LIKELY, f"did not pick {n} (score {sc_:.3f})")
if A2:
    n = "a_second_photo" + os.path.splitext(A2)[1]
    notes.append(f"a different photo of A scored {got.get(n, {}).get('score', 0):.3f} (0.52 = likely, 0.60 = sure)")
heic = got.get("a_heic.heic")
if heic:
    s, b_ = call(f"/api/view?f={heic['file']}", parse=False)
    check(s == 200 and isinstance(b_, bytes) and len(b_) > 2000, f"HEIC photo shown ({s}, {len(b_)} bytes)")
clip = got.get("clip.mp4")
if clip:
    s, _ = call(f"/api/video?f={clip['file']}", parse=False, extra={"Range": "bytes=0-1023"})
    check(s in (200, 206), f"video plays in the app ({s})")
if items and items[0].get("faces"):
    s, b_ = call(f"/api/thumb?face={items[0]['faces'][0]}", parse=False)
    check(s == 200, "face thumbnail")
pitems = [i for i in items if i.get("kind") == "photo" and i.get("score", 0) >= LIKELY]
photos, pfaces = [i["file"] for i in pitems], [i.get("face") or 0 for i in pitems]
d = {}
for _ in range(30):
    s, d = call("/api/describe", {"text": "in a room", "files": photos, "faces": pfaces})
    if not isinstance(d, dict) or not d.get("waiting"):
        break
    time.sleep(1)
scored = len(d.get("scores", [])) if isinstance(d, dict) else 0
check(s == 200 and scored == len(photos), f"describe scored {scored} of {len(photos)} photos")
try:
    con = sqlite3.connect(f"file:{os.path.join(DATA, 'index.db')}?mode=ro", uri=True)
    nb = con.execute(f"SELECT COUNT(*) FROM bodies WHERE face IN ({','.join(map(str, pfaces)) or '0'})").fetchone()[0]
    con.close()
    check(nb == len(pfaces), f"person views made ({nb} of {len(pfaces)})")
except Exception as e:
    notes.append(f"person views not checked ({e})")

print("4b. Tidy up (copies, topics, " + ("Trash" if MAC else "Recycle Bin") + ")", flush=True)
d = {}
for _ in range(60):                     # the tidy-up fingerprints are made during the scan; allow a moment
    s, d = call("/api/tidy/dupes", {})
    if isinstance(d, dict) and d.get("photos") and d.get("ready") == d.get("photos"):
        break
    time.sleep(1)
check(isinstance(d, dict) and d.get("photos") and d.get("ready") == d.get("photos"),
      f"tidy-up fingerprints for every photo ({d.get('ready') if isinstance(d, dict) else '?'} of "
      f"{d.get('photos') if isinstance(d, dict) else '?'})")
grp = next((g for g in (d.get("groups") or []) if any(i["name"] == "a_copy.jpg" for i in g["items"])), None) \
    if isinstance(d, dict) else None
names = {i["name"] for i in grp["items"]} if grp else set()
check("a_original.jpg" in names, f"the planted copy is grouped with its original ({sorted(names)[:6]})")
check(not names & set(want_not), "no one else's photo in that group")
s, tp = call("/api/tidy/topics", {})
check(s == 200 and isinstance(tp, dict) and bool(tp.get("topics")), "topics listed")
victim = next((i for i in grp["items"] if i["name"] == "a_copy.jpg"), None) if grp else None
if check(victim is not None, "copy to bin found"):
    s, r = call("/api/trash", {"files": [victim["file"]]})
    gone = not os.path.exists(os.path.join(PH, "a_copy.jpg"))
    check(isinstance(r, dict) and r.get("moved") == 1 and gone,
          f"test copy moved to the {'Trash' if MAC else 'Recycle Bin'} ({r})")
    s, d2 = call("/api/tidy/dupes", {})
    check(not any(i["file"] == victim["file"] for g in (d2.get("groups") or []) for i in g["items"]),
          "binned copy no longer listed")

print("5. close and open again", flush=True)
call("/api/quit", {})
wait_closed(p, rt, "close")
p, rt, took = start(DATA, fresh=False)
if check(p is not None, f"opened again ({took:.1f} s)"):
    t0, seen, sc = time.time(), False, {}
    while time.time() - t0 < 180:
        sc = call("/api/status")[1].get("scan") or {}
        seen = seen or bool(sc.get("auto"))
        if seen and not sc.get("active"):
            break
        time.sleep(1)
    check(seen, "checked for new photos by itself")
    check(not sc.get("todo"), f"found nothing new ({sc.get('todo')})")
    call("/api/quit", {})
    wait_closed(p, rt, "second close")

if MAC:
    print("6. the real Mac app (Dock icon)", flush=True)
    DOCK = os.path.join(SCR, "dock")
    p, rt, took = start(DOCK, dock=True)
    if check(p is not None, f"Dock app started ({took:.1f} s)"):
        time.sleep(3)
        try:
            q = subprocess.run(["/usr/bin/osascript", "-e", 'tell application id "app.facefinder.mac" to quit'],
                               capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:     # macOS is holding the question "allow control?" with nobody to answer
            q = subprocess.CompletedProcess([], 1, "", "no answer in 60 s")
        if q.returncode == 0:
            wait_closed(p, rt, "Quit from the menu")
        else:
            notes.append("Quit from the menu not checked (macOS did not let the test ask: "
                         + (q.stderr or "").strip()[:120] + ")")
            call("/api/quit", {})
            wait_closed(p, rt, "Dock app close")
    p, rt, took = start(DOCK, dock=True, fresh=False)
    if check(p is not None, "Dock app started again"):
        time.sleep(2)
        call("/api/quit", {})
        wait_closed(p, rt, "Dock app close from the window")

problems = []
for dd in (DATA, os.path.join(SCR, "dock")):
    lf = os.path.join(dd, "facefinder.log")
    if os.path.exists(lf):
        with open(lf, encoding="utf-8") as f:
            problems += [l for l in f.read().splitlines() if " ERROR " in l or " WARNING " in l or "Traceback" in l]
check(not problems, f"no problems in the log ({len(problems)})")
for l in problems[:20]:
    print("     ", l[:300])
for n in notes:
    print("  note:", n)
print(("PASSED" if not fails else f"FAILED {len(fails)}: " + "; ".join(fails)), flush=True)
sys.exit(1 if fails else 0)
