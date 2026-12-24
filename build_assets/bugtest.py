"""Checks the mistakes fixed in 2.5 stay fixed: unplugged disks, sleeping laptops, sudden stops, moved folders, the
Recycle Bin rules, copying, one copy of the app at a time. Uses only made-up files in a temporary folder and pretend face
models; the "bin" is a pretend folder too, except where it says so. Takes about half a minute.
    .venv\\Scripts\\python.exe build_assets\\bugtest.py        (FF_SRC = another source folder, to compare versions)"""
import os
import sys
import json
import time
import shutil
import sqlite3
import tempfile
import threading
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("FF_SRC") or ROOT
SCR = os.path.join(tempfile.gettempdir(), "FaceFinder-bugtest" + ("-other" if SRC != ROOT else ""))
shutil.rmtree(SCR, ignore_errors=True)   # from last time
os.makedirs(SCR)
os.environ["FACEFINDER_DATA"] = os.path.join(SCR, "data")
sys.path.insert(0, SRC)
import numpy as np                       # noqa: E402
import cv2                               # noqa: E402
import facefinder as ff                  # noqa: E402
from facefinder import store, scanner, engine, plat, tidy   # noqa: E402

fails = []
real_time, real_open = time.time, scanner.Scan._open


class Models:                            # pretend face models: every photo has one face
    device, broken = "test", False

    def analyze(self, img, **k):
        if Models.broken:
            raise RuntimeError("graphics chip was reset")
        v = np.random.default_rng(1).normal(size=512).astype(np.float32)
        return [((.2, .2, .3, .3), .9, v / np.linalg.norm(v), 20.0)] if img.any() else []


class Scene:                             # pretend describe model
    def embed_text(self, rows):
        return np.zeros((len(rows), 512), np.float32)

    def __getattr__(self, name):
        raise RuntimeError("not needed in this test")


scanner.models = Models
scanner.scene_model = Scene
scanner.keep_awake = lambda on: awake.append(on)
scanner.log.disabled = True
awake, rng = [], np.random.default_rng(3)


def photo(path, w=300, h=200):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, rng.integers(0, 255, (h, w, 3), np.uint8))
    return path


def disk(name, n=3):
    d = os.path.join(SCR, name)
    for k in range(n):
        photo(os.path.join(d, "Pics", f"IMG_{k}.jpg"))
    return {"root": d + os.sep, "kind": "disk", "label": name, "letter": "", "serial": name, "total": 10**12,
            "free": 10**11, "cloud": False, "bin": True}


def scan(d, folder=None, auto=False, kinds=("photo", "video"), before=None):
    s = scanner.Scan(d, folder, "fast", kinds)
    s.st["auto"] = auto
    if before:
        before(s)
    s.start()
    s.join(40)
    return s


def rows(serial):
    return store.db().execute("SELECT f.id, f.rel, f.error, f.nfaces FROM files f JOIN volumes v ON v.id=f.vol "
                              "WHERE v.serial=? ORDER BY f.rel", (serial,)).fetchall()


def fresh_db():
    store.db().close()
    store._local.con = None


def t_unplugged_whole_disk():
    "scanning a disk that is not there keeps everything known about it"
    d = disk("usb1")
    scan(d)
    os.rename(d["root"].rstrip(os.sep), os.path.join(SCR, "usb1-away"))
    time.sleep(1.1)                     # (scans are told apart by the second they start in)
    s = scan(d)
    assert len(rows("usb1")) == 3, f"{len(rows('usb1'))} of 3 photos left"
    assert s.st["phase"] == "failed" and "unplugged" in s.st["message"], s.st["phase"]


def t_sleep():
    "a laptop that sleeps for 8 hours does not make a healthy photo 'took too long'"
    d, jump = disk("sleepy", 1), [0]

    def slow(self, i, task):
        time.sleep(1.2)
        jump[0] = 8 * 3600
        time.sleep(1.2)
        return real_open(self, i, task)
    scanner.Scan._open, scanner.time.time = slow, lambda: real_time() + jump[0]
    try:
        scan(d)
    finally:
        scanner.Scan._open, scanner.time.time = real_open, real_time
    assert [r[2] for r in rows("sleepy")] == [None], rows("sleepy")


def t_sudden_stop():
    "a file that was open at one sudden stop is read again; at two stops in a row it is skipped"
    d = disk("crash", 1)
    vid = store.remember_volume(d)
    p = os.path.join(d["root"], "Pics", "IMG_0.jpg")
    st = os.stat(p)
    item = {"0": {"vol": vid, "rel": os.path.join("Pics", "IMG_0.jpg"), "kind": "photo", "size": st.st_size,
                  "mtime": st.st_mtime_ns // 1_000_000}}

    def stop():
        with open(store.JOURNAL, "w", encoding="utf-8") as f:
            json.dump(item, f)
        store._recover_journal(store.db())
    stop()
    assert not rows("crash"), "blamed after one stop"
    stop()
    assert rows("crash")[0][2].startswith("skipped"), rows("crash")
    s = scan(d)
    assert s.st["todo"] == 0, "opened again after two stops"


def t_try_again():
    "a file that could not be read is tried once more, then left alone until it changes"
    d = disk("bad", 1)
    p = os.path.join(d["root"], "Pics", "broken.jpg")
    with open(p, "wb") as f:
        f.write(b"\xff\xd8\xff" + b"no photo" * 4000)
    todo = [scan(d).st["todo"] for _ in range(4)]
    assert todo == [2, 1, 0, 0], todo


def t_moved():
    "a renamed folder keeps its faces instead of being read again"
    d = disk("mover", 5)
    scan(d)
    before = [r[0] for r in rows("mover")]
    os.rename(os.path.join(d["root"], "Pics"), os.path.join(d["root"], "Goa 2024"))
    s = scan(d)
    after = rows("mover")
    assert s.st["todo"] == 0 and [r[0] for r in after] == before and "Goa" in after[0][1], (s.st["todo"], after[:1])
    shutil.copytree(os.path.join(d["root"], "Goa 2024"), os.path.join(d["root"], "Copy"))
    s = scan(d)
    assert s.st["todo"] == 5 and len(rows("mover")) == 10, "a copied folder is new, not moved"


def t_engine_dies():
    "when the graphics chip fails, the scan stops instead of calling every photo unreadable"
    d = disk("gpu", 12)
    Models.broken = True
    try:
        s = scan(d)
    finally:
        Models.broken = False
    assert s.st["phase"] == "failed" and not any(r[2] for r in rows("gpu")), (s.st["phase"], len(rows("gpu")))
    assert scan(d).st["phase"] == "done" and len(rows("gpu")) == 12


def t_cloud_only():
    "a photo that is now only online stays in the index"
    if os.name != "nt":
        return
    import ctypes
    d = disk("cloud", 2)
    scan(d)
    ctypes.windll.kernel32.SetFileAttributesW(os.path.join(d["root"], "Pics", "IMG_0.jpg"), 0x1000)
    time.sleep(1.1)
    s = scan(d)
    assert len(rows("cloud")) == 2 and s.st["cloud_skipped"] == 1, rows("cloud")


def t_video_unplugged():
    "a video cut short because its disk was pulled out is not saved as finished"
    d = disk("vid", 0)
    os.makedirs(d["root"])
    with open(os.path.join(d["root"], "a.mp4"), "wb") as f:
        f.write(b"0" * 300_000)

    def cut(self, i, task):
        os.rename(d["root"].rstrip(os.sep), os.path.join(SCR, "vid-away"))
        return {"faces": [], "taken": None, "duration": 60, "error": None}
    scanner.Scan._open = cut
    try:
        s = scan(d)
    finally:
        scanner.Scan._open = real_open
    assert not rows("vid") and s.st["phase"] == "failed", (rows("vid"), s.st["phase"])


def t_no_false_unfinished():
    "an automatic check that is interrupted does not say 'scan not finished'"
    d = disk("auto")
    scan(d)
    scan(d, auto=True, before=lambda s: s.stop())
    assert store.unfinished_get("auto") is None


def t_pause_lets_sleep():
    "a paused scan lets the laptop sleep and does not keep the app open"
    d = disk("pause", 1)
    awake.clear()
    s = scanner.Scan(d, None, "fast")
    s.pause()
    s.start()
    time.sleep(1.5)
    now = list(awake)
    app = ff.App(1, "x")
    app.scan, app.last_ping, closed = s, 0, []
    app.quit = lambda: closed.append(1)
    ff.time.sleep, real = (lambda x: None), time.sleep
    try:
        t = threading.Thread(target=ff.watchdog, args=(app,), daemon=True)
        t.start()
        t.join(1)
    finally:
        ff.time.sleep = real
    app.last_ping = 0
    s.resume()
    s.join(20)
    assert now == [True, False] and closed, (now, closed)
    assert awake[-2:] == [True, False] and len(rows("pause")) == 1, awake


def t_small_pictures():
    "old small pictures go when the photo changes; an empty one is made again"
    d = disk("thumb", 1)
    scan(d)
    fid = rows("thumb")[0][0]
    p = os.path.join(store.THUMB_DIR, f"p{fid}.jpg")
    open(p, "wb").close()
    store.drives, real = (lambda max_age=0: [d]), store.drives
    try:
        assert ff.App(1, "x").photo_thumb(fid), "empty picture shown"
    finally:
        store.drives = real
    assert os.path.getsize(p) > 0
    photo(os.path.join(d["root"], "Pics", "IMG_0.jpg"), 320)
    scan(d)
    assert not os.path.exists(p), "old picture still there"


def t_huge_picture():
    "a picture over 400 megapixels is 'too large', not opened"
    from PIL import Image
    p = os.path.join(SCR, "huge.png")
    Image.new("1", (21000, 21000)).save(p)
    t = time.time()
    assert engine.load_photo(p)[2] == "too large" and time.time() - t < 1, engine.load_photo(p)[2]


def with_looks(name, files, scene=0):
    """A disk with some photos and pretend tidy-up fingerprints: files = {name: (hash, content seed, size in px)}"""
    d = disk(name, 0)
    for n in files:
        p = os.path.join(d["root"], n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(np.random.default_rng(files[n][1]).bytes(40_000))
    scan(d)                                                       # (not real photos: they get an error, which is fine here)
    con = store.db()
    v = np.zeros(512, np.float16)
    v[scene] = 1
    ids = {}
    for fid, rel, _, _ in rows(name):
        h, _, px = files[rel]
        con.execute("UPDATE files SET error=NULL WHERE id=?", (fid,))
        store.save_look(con, fid, (h, v.tobytes(), px, px))
        ids[rel] = fid
    con.commit()
    if hasattr(store, "looks_changed"):
        store.looks_changed()
    return d, ids


def t_bin_rules():
    "the bin takes only true copies, never the last photo of a group, never from a disk without a bin"
    d, ids = with_looks("bin1", {"best.jpg": (0, 1, 900), "copy.jpg": (0, 1, 900), "other.jpg": (0, 2, 900),
                                 "small.jpg": (1, 3, 300), "edited.jpg": (3, 4, 200)})
    u, uids = with_looks("bin2", {"pen.jpg": (0, 1, 900)})
    u["bin"] = False
    binned = []
    store.drives, real = (lambda max_age=0: [d, u]), store.drives
    plat.to_trash, real_bin = (lambda p: (binned.append(os.path.basename(p)), os.remove(p))[0] is None), plat.to_trash
    try:
        app = ff.App(1, "x")
        g = app.tidy_dupes()["groups"]
        assert len(g) == 1 and len(g[0]["items"]) == 6, g
        twins = {i["name"] for i in g[0]["items"] if i["twin"]}
        assert twins and "small.jpg" not in twins and "pen.jpg" not in twins, twins
        with open(os.path.join(d["root"], "edited.jpg"), "ab") as f:
            f.write(b"more")
        r = app.trash([ids["edited.jpg"], uids["pen.jpg"]])
        assert not binned and r["changed"] == 1 and r["nobin"] == 1, (binned, r)
        r = app.trash([ids["other.jpg"]])      # same size, same hash, but not the same inside
        assert not binned and r["changed"] == 1, (binned, r)
        r = app.trash([ids["copy.jpg"], ids["small.jpg"]])
        assert binned == ["copy.jpg", "small.jpg"] and r["moved"] == 2, (binned, r)
        u["root"] = os.path.join(SCR, "nowhere") + os.sep
        os.remove(os.path.join(d["root"], "edited.jpg"))
        r = app.trash([ids["best.jpg"], ids["other.jpg"]])
        assert r["last"] == 1 and r["changed"] == 1 and len(binned) == 2, (binned, r)
    finally:
        store.drives, plat.to_trash = real, real_bin


def t_project_copies():
    "copies inside a website, video project or program are not marked for the bin by themselves"
    pic = (0, 1, 900)
    d, ids = with_looks("work", {"a.jpg": pic, "b.jpg": pic, os.path.join("site", "img", "a.jpg"): pic,
                                 os.path.join(".tool", "a.jpg"): pic}, scene=2)
    open(os.path.join(d["root"], "site", "package.json"), "w").close()
    store.drives, real = (lambda max_age=0: [d]), store.drives
    try:
        g = [x for x in ff.App(1, "x").tidy_dupes()["groups"] if {i["file"] for i in x["items"]} & set(ids.values())]
        assert len(g) == 1 and len(g[0]["items"]) == 4, g
        marked = {i["file"] for i in g[0]["items"] if i["twin"]}
        assert len(marked) == 1 and marked < {ids["a.jpg"], ids["b.jpg"]}, (marked, ids)
    finally:
        store.drives = real


def t_no_chains():
    "look-alikes are compared with the best copy, not with each other in a chain"
    d, ids = with_looks("chain", {f"{k}.jpg": ((1 << (6 * k)) - 1, 10 + k, 900 - 100 * k) for k in range(6)}, scene=1)
    mine = set(ids.values())
    g = [x["files"] for x in (tidy.find_duplicates() if SRC == ROOT else tidy.find_duplicates(None)) if mine & set(x["files"])]
    assert max(len(x) for x in g) < 4, [len(x) for x in g]


def t_copying():
    "copying: a half copy, or another photo with the same name and size, is not 'already there'"
    d = disk("copy", 2)
    for k in range(2):
        os.utime(os.path.join(d["root"], "Pics", f"IMG_{k}.jpg"), (1.5e9, 1.5e9))
    scan(d)
    ids = [r[0] for r in rows("copy")]
    out = os.path.join(SCR, "out")
    os.makedirs(out)
    src = os.path.join(d["root"], "Pics", "IMG_0.jpg")
    with open(os.path.join(out, "IMG_0.jpg"), "wb") as f:          # same size, but empty inside: cut off long ago
        f.write(b"\0" * os.path.getsize(src))
    store.drives, real = (lambda max_age=0: [d]), store.drives
    app = ff.App(1, "x")
    try:
        app.start_copy(ids, out)
        while app.copy["active"]:
            time.sleep(.05)
        first = dict(app.copy)
        app.start_copy(ids, out)
        while app.copy["active"]:
            time.sleep(.05)
    finally:
        store.drives = real
    assert first["copied"] == 2 and app.copy["skipped"] == 2, (first, app.copy)
    assert not [n for n in os.listdir(out) if n.endswith(".ffpart")] and len(os.listdir(out)) == 3, os.listdir(out)


def t_queue_and_clicks():
    "a waiting disk that was pulled out is not scanned; a click on Scan wins over the automatic check"
    a, b = disk("qa"), disk("qb")
    app, here = ff.App(1, "x"), [a, b]
    store.drives, real = (lambda max_age=0: list(here)), store.drives
    try:
        scan(b)
        app.scan_queue.extend([(b, None, ("photo",))])
        here.remove(b)
        app._next_scan()
        assert app.scan is None and len(rows("qb")) == 3
        app.auto, app.scan = True, scanner.Scan(a, None, "gentle")
        app.scan.pause()                                          # still busy
        app.scan.start()
        r = app.start_scan(["qa"])
        assert r.get("ok"), r
        app.scan.join(20)
        assert len(rows("qa")) == 3
    finally:
        store.drives = real


def t_cookies():
    "another program's odd cookie does not lock the window out"
    class H:
        headers = {"Cookie": 'theirs={"a":1, b}; ff1=secret'}
        app = type("A", (), {"cookie": "ff1", "token": "secret"})
    assert ff.Handler._cookie_ok(H)
    H.headers = {"Cookie": "ff1=wrong"}
    assert not ff.Handler._cookie_ok(H)


def t_shrink_and_damage():
    "the index gives unused space back; a damaged one is put aside and the app still starts"
    con = store.db()
    con.execute("CREATE TABLE junk(b BLOB)")
    con.executemany("INSERT INTO junk VALUES(?)", ((os.urandom(100_000),) for _ in range(700)))
    con.commit()
    con.execute("DROP TABLE junk")
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    fresh_db()
    big = os.path.getsize(store.DB_PATH)
    store.init_db()
    assert os.path.getsize(store.DB_PATH) < big / 5, (big, os.path.getsize(store.DB_PATH))
    assert store.db().execute("SELECT COUNT(*) FROM files").fetchone()[0] == n
    data = os.path.join(SCR, "damaged")
    os.makedirs(data)
    with open(os.path.join(data, "index.db"), "wb") as f:
        f.write(b"not a database any more" * 1000)
    r = subprocess.run([sys.executable, "-c", "import store; print(store.init_db()); store.people_list()"], text=True,
                       capture_output=True, env=dict(os.environ, FACEFINDER_DATA=data, PYTHONPATH=SRC))
    aside = [n for n in os.listdir(data) if n.startswith("index.damaged-")]
    assert r.returncode == 0 and aside and aside[0] in r.stdout, (r.returncode, r.stderr[-200:])


def t_one_copy():
    "two starts at the same moment leave one app; after a sudden stop the next start works"
    data = os.path.join(SCR, "two")
    env = dict(os.environ, FACEFINDER_DATA=data, PYTHONPATH=SRC)
    cmd = [sys.executable, os.path.join(SRC, "facefinder.py"), "--no-browser"]
    ps = [subprocess.Popen(cmd, env=env) for _ in range(2)]
    t0 = time.time()
    try:
        while time.time() - t0 < 25 and not (os.path.exists(os.path.join(data, "runtime.json")) and
                                             sum(p.poll() is None for p in ps) == 1):
            time.sleep(.2)
        alive = [p for p in ps if p.poll() is None]
        assert len(alive) == 1, f"{len(alive)} copies running"
        alive[0].kill()
        alive[0].wait()
        os.remove(os.path.join(data, "runtime.json"))
        ps.append(subprocess.Popen(cmd, env=env))
        t0 = time.time()
        while not os.path.exists(os.path.join(data, "runtime.json")) and time.time() - t0 < 20:
            time.sleep(.1)
        assert os.path.exists(os.path.join(data, "runtime.json")) and ps[-1].poll() is None, "no start after a sudden stop"
    finally:
        for p in ps:
            if p.poll() is None:
                p.kill()


store.init_db()
for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("t_")]:
    t = real_time()
    try:
        fn()
        print(f"  ok    {fn.__doc__}  ({real_time() - t:.1f} s)", flush=True)
    except Exception as e:
        fails.append(name)
        print(f"  FAIL  {fn.__doc__}\n          {type(e).__name__}: {str(e)[:300]}", flush=True)
try:
    fresh_db()
except sqlite3.Error:
    pass
shutil.rmtree(SCR, ignore_errors=True)
print("PASSED" if not fails else f"FAILED {len(fails)}: {', '.join(fails)}", flush=True)
os._exit(1 if fails else 0)
