"""Face Finder scanner: walks a disk or folder, looks for faces in every new or changed photo
and video, and saves them. Built to stay out of the way:
- runs at low priority (other apps always go first) and uses the graphics chip when it can
- only 1-6 pictures are open at once, so memory stays small
- pauses itself on low battery, keeps the laptop awake while it works
- can be paused, stopped and carried on later; unchanged files are never redone
- a broken file can never hang or crash the scan for good
"""
import os
import gc
import json
import time
import queue
import logging
import threading

import numpy as np
import cv2

import plat
import engine
import faces as fm
import store
import scene
import tidy
from PIL import Image
from plat import keep_awake, set_priority, restore_priority, battery
from plat import thread_background as _thread_background

log = logging.getLogger("facefinder")
cv2.setNumThreads(1)   # our own helper threads do the parallel work; no hidden extra threads

SKIP_ANYWHERE = {"$recycle.bin", "system volume information", "appdata", "node_modules", ".git", "__pycache__",
                 ".venv", "venv", "site-packages", "$windows.~bt", "$windows.~ws", "$winreagent", "$sysreset",
                 "config.msi", "windows.old", ".cache", ".thumbnails", ".trash", ".trashes", ".spotlight-v100",
                 ".fseventsd", ".documentrevisions-v100", ".temporaryitems", ".mobilebackups"}
# Mac: apps, plug-ins and the like are folders too, but never hold anyone's photos
MAC_PACKAGES = (".app", ".framework", ".bundle", ".plugin", ".kext", ".appex", ".xpc", ".dsym", ".prefpane",
                ".saver", ".qlgenerator", ".mdimporter")
MIN_SIZE = {"photo": 12 * 1024, "video": 100 * 1024}  # tiny files are icons and app pictures, not real photos

# Scan ORDER (nothing is ever skipped because of these, it only decides what comes first):
# 0 = the person's own picture folders, 1 = other folders in their user folder, 2 = the rest of the laptop disk,
# 3 = program/project folders and dot-folders (render frames, app pictures). Camera files come before screenshots.
LIBRARY = {"desktop", "pictures", "downloads", "documents", "videos", "movies", "my pictures", "my videos",
           "my documents"}
LIBRARY_PREFIX = ("onedrive", "icloud", "dropbox", "google drive", "my drive")
PROJECT_MARKERS = {".git", "node_modules", "package.json", "pyproject.toml", "cargo.toml", "go.mod", ".venv",
                   "venv", "pom.xml", "build.gradle", ".hyperframes"}
CAMERA_EXT = {".jpg", ".jpeg", ".jfif", ".heic", ".heif"}

A_HIDDEN, A_SYSTEM, A_REPARSE = 0x2, 0x4, 0x400
A_CLOUD_ONLY = 0x1000 | 0x40000 | 0x400000  # online-only files (OneDrive etc.): opening them would download them
SF_DATALESS = 0x40000000                     # Mac: an iCloud Drive file that is only online (same reason)
SEP = os.sep
TAG_JUNCTION, TAG_SYMLINK = 0xA0000003, 0xA000000C

MAC = plat.NAME == "mac"
CPU = os.cpu_count() or 4
SPEEDS = {"gentle": 1, "normal": 2, "fast": max(2, min(6, CPU - 2))}   # pictures opened at the same time
VIDEO_THREADS = {"gentle": 1, "normal": 2, "fast": 4}
HW_VIDEO_MIN = 30 * 1024 * 1024        # the graphics chip decodes videos bigger than this
VIDEO_DEDUP_SECONDS, VIDEO_DEDUP_SIM = 10.0, 0.80
PHOTO_LIMIT = 600                      # seconds before a stuck photo is given up
VIDEO_PRIOR_BPS = 15e6                 # first guess of video speed for the time-left estimate
LOW_BATTERY = 20



# ---------------------------------------------------------------- the face models (loaded only when needed)

_models = None
_models_lock = threading.Lock()
_models_used = 0.0


def models():
    global _models, _models_used
    with _models_lock:
        if _models is None:
            _models = fm.FaceModels(threads=max(1, min(4, CPU // 2)), cache_dir=store.OV_CACHE)
            log.info("face models ready on %s", _models.device)
        _models_used = time.time()
        return _models


def models_device():
    m = _models
    return m.device if m else None


_scene = None
_scene_lock = threading.Lock()
_scene_used = 0.0


def scene_model():
    """The "describe the photo" model (picture side on the graphics chip, word side on the processor)."""
    global _scene, _scene_used
    with _scene_lock:
        if _scene is None:
            _scene = scene.SceneModel(threads=max(1, min(4, CPU // 2)), cache_dir=store.OV_CACHE)
        _scene_used = time.time()
        return _scene


def release_models_if_idle(idle=600):
    """Give the memory back when nothing has used the models for a while."""
    global _models, _scene
    with _models_lock:
        if _models is not None and time.time() - _models_used > idle:
            _models = None
            gc.collect()
            log.info("face models unloaded (idle)")
    with _scene_lock:
        if _scene is not None and time.time() - _scene_used > idle:
            _scene = None
            gc.collect()
            log.info("describe model unloaded (idle)")



def is_top(d, root):
    """Disk root, a user's home folder or one of their picture/document folders: a stray file there
    (say a package.json on the Desktop) must not make the whole folder a project."""
    parts = d[len(root):].strip(SEP).lower().split(SEP) if len(d) > len(root) else []
    if not parts:
        return True
    if parts[0] != "users":
        return False
    return len(parts) <= 2 or (len(parts) == 3 and (parts[2] in LIBRARY or parts[2].startswith(LIBRARY_PREFIX)))


def in_project(path, drive, known):
    """Is this picture part of a program, website or video project? Copies there are usually needed where they are.
    known = {folder: answer}, kept by the caller while it asks about many files."""
    root = drive["root"]
    parts = path[len(root):].split(SEP)[:-1]
    if drive["kind"] == "laptop" and (not parts or parts[0].lower() != "users"):
        return True                                 # games, drivers and tools outside the user folders
    d = root
    for name in parts:
        d += name + SEP
        if d not in known:
            known[d] = name.startswith(".") or (not is_top(d, root) and
                                                any(os.path.exists(d + m) for m in PROJECT_MARKERS))
        if known[d]:
            return True
    return False


def online_only(path):
    """A OneDrive / iCloud Drive file that is not on this computer right now: opening it would download it."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    return bool(getattr(st, "st_file_attributes", 0) & A_CLOUD_ONLY or getattr(st, "st_flags", 0) & SF_DATALESS)


# ---------------------------------------------------------------- crash journal

class Journal:
    """Remembers which files are open right now. If the app is ever killed twice by a broken file,
    that file is skipped next time instead of stopping the scan again."""

    def __init__(self):
        self.lock = threading.Lock()
        self.items = {}

    def _write(self):
        try:
            with open(store.JOURNAL, "w", encoding="utf-8") as f:
                json.dump(self.items, f)
        except OSError:
            pass

    def add(self, key, item):
        with self.lock:
            self.items[key] = item
            self._write()

    def remove(self, key):
        with self.lock:
            if self.items.pop(key, None) is not None:
                self._write()

    def clear(self):
        with self.lock:
            self.items = {}
            try:
                os.remove(store.JOURNAL)
            except OSError:
                pass


# ---------------------------------------------------------------- the scan

class Scan(threading.Thread):
    def __init__(self, drive, folder=None, speed="normal", kinds=("photo", "video")):
        super().__init__(daemon=True, name="scan")
        self.drive = drive                      # entry from store.drives()
        self.root = drive["root"]               # e.g. "E:\\" or on a Mac "/" and "/Volumes/Photos/"
        self.start_dir = folder or self.root
        rel = os.path.relpath(self.start_dir, self.root) if folder else ""
        self.prefix = "" if rel in ("", ".") else rel.rstrip(SEP) + SEP
        self.speed = speed if speed in SPEEDS else "normal"
        self.kinds = tuple(k for k in ("photo", "video") if k in kinds) or ("photo", "video")
        self.paused = False
        self.auto_paused = False
        self.stop_flag = False
        self.data_dir = os.path.normcase(store.DATA_DIR)
        self.app_dir = os.path.normcase(fm.RES_DIR)
        self.walk_errors = []
        self.no_start = False                   # the disk or folder to scan could not be opened
        self.again = set()                      # files that could not be read last time: tried once more
        self.skip_at_root = (plat.SKIP_AT_ROOT if drive.get("kind") == "laptop" else plat.SKIP_AT_ROOT_OTHER)
        mark = getattr(plat, "STARTUP_COPY_MARK", None)       # Mac: a USB disk that is a copy of macOS
        if mark and drive.get("kind") != "laptop" and os.path.isdir(os.path.join(self.root, *mark)):
            self.skip_at_root = self.skip_at_root | plat.SKIP_AT_ROOT
        self.journal = Journal()
        self.tasks = queue.Queue()
        self.results = queue.Queue()
        self.inflight = {}                      # task index -> [worker id, active seconds at start, limit]
        self.vprog = {}                         # task index -> share of that video looked at so far (0..1)
        self.worker_gen = {}
        self.prio_gen = 0
        self.active_time = 0.0
        self.st = {"active": True, "phase": "counting", "disk": drive["label"] or (f"Disk {drive['letter']}:" if drive["letter"] else "Disk"),
                   "letter": drive["letter"], "serial": drive["serial"], "kinds": list(self.kinds),
                   "folder": self.start_dir, "found": 0, "todo": 0, "done": 0, "photos": 0, "videos": 0,
                   "todo_photos": 0, "todo_videos": 0, "faces": 0, "errors": 0, "eta": None,
                   "paused": False, "pause_reason": "", "current": "", "current_pct": None, "speed": self.speed,
                   "cloud_skipped": 0, "todo_prep": 0, "prep": 0,
                   "message": "", "removed": 0, "started": time.time(), "finished": None, "device": None}

    # -------------------------------------------------- controls
    def pause(self):
        self.paused = True
        self.auto_paused = False
        self.st["paused"] = True
        self.st["pause_reason"] = ""

    def resume(self):
        self.paused = False
        self.auto_paused = False
        self.st["paused"] = False
        self.st["pause_reason"] = ""

    def stop(self):
        self.stop_flag = True
        self.paused = False

    def set_speed(self, speed):
        if speed in SPEEDS:
            self.speed = speed
            self.st["speed"] = speed
            set_priority(speed)
            self.prio_gen += 1

    def _hold(self):
        """Used inside long videos: waits while paused; True means stop now."""
        while self.paused and not self.stop_flag:
            time.sleep(0.3)
        return self.stop_flag

    # -------------------------------------------------- walking
    def _is_top(self, d):
        return is_top(d, self.root)

    def _rank(self, rel, low):
        """Smaller = scanned sooner. Only changes the ORDER of the scan."""
        if low:
            r = 3
        elif self.drive.get("kind") != "laptop":
            r = 0                                   # USB and extra disks: mostly the person's own pictures
        else:
            parts = rel.lower().split(SEP)
            if parts[0] != "users":
                r = 2                               # games, drivers and tools outside the user folders
            elif len(parts) > 3 and (parts[2] in LIBRARY or parts[2].startswith(LIBRARY_PREFIX)):
                r = 0
            elif len(parts) > 5 and parts[2] == "library" and parts[3] in ("mobile documents", "cloudstorage"):
                r = 0                               # Mac: iCloud Drive, Google Drive, OneDrive, Dropbox
            else:
                r = 1
        return r, 0 if os.path.splitext(rel)[1].lower() in CAMERA_EXT else 1

    def _mac_only(self, d):
        """Mac: inside a few special folders only some sub-folders hold photos. None = look at all of them."""
        if not MAC:
            return None
        low = d.lower()
        if low.endswith(".photoslibrary"):
            return {"originals", "masters"}         # the Photos app's own copies of the pictures, not its caches
        parts = low[len(self.root):].strip(SEP).split(SEP) if len(d) > len(self.root) else []
        if self.drive.get("kind") == "laptop" and len(parts) == 3 and parts[0] == "users" and parts[2] == "library":
            return {"mobile documents", "cloudstorage"}   # iCloud Drive and other cloud folders; the rest is app data
        return None

    def _walk(self):
        stack = [(self.start_dir, False)]
        whole_disk = self.start_dir == self.root
        while stack:
            if self.stop_flag:
                return
            d, low = stack.pop()
            try:
                with os.scandir(d) as it:
                    entries = list(it)
            except OSError:
                if d == self.start_dir:
                    self.no_start = True
                    return
                self.walk_errors.append(d[len(self.root):].rstrip(SEP) + SEP)
                continue
            if not low and not self._is_top(d):
                low = any(e.name.lower() in PROJECT_MARKERS for e in entries)
            only = self._mac_only(d)
            subdirs = []
            for e in entries:
                try:
                    if e.is_dir(follow_symlinks=False):
                        name = e.name.lower()
                        if name in SKIP_ANYWHERE or (whole_disk and d == self.root and name in self.skip_at_root):
                            continue
                        if only is not None and name not in only:
                            continue
                        if MAC and name.endswith(MAC_PACKAGES):
                            continue
                        st = e.stat(follow_symlinks=False)
                        a = getattr(st, "st_file_attributes", 0)
                        if a & A_REPARSE and getattr(st, "st_reparse_tag", 0) in (TAG_JUNCTION, TAG_SYMLINK):
                            continue
                        if a & A_SYSTEM and a & A_HIDDEN:
                            continue
                        p = os.path.normcase(e.path)
                        if p == self.app_dir or p == self.data_dir:
                            continue
                        subdirs.append((e.path, low or name.startswith(".")))
                    elif e.is_file(follow_symlinks=False):
                        kind = engine.media_kind(e.name)
                        if kind not in self.kinds:
                            continue
                        st = e.stat(follow_symlinks=False)
                        if getattr(st, "st_file_attributes", 0) & A_CLOUD_ONLY or getattr(st, "st_flags", 0) & SF_DATALESS:
                            self.st["cloud_skipped"] += 1
                            yield e.path, kind, None, None, low      # no size: only online now, not to be opened
                            continue
                        if st.st_size < MIN_SIZE[kind]:
                            continue
                        yield e.path, kind, st.st_size, st.st_mtime_ns // 1_000_000, low
                except OSError:
                    self.walk_errors.append(e.path[len(self.root):])
                    continue
            stack.extend(sorted(subdirs, key=lambda s: s[0], reverse=True))  # folders in name order

    # -------------------------------------------------- main
    def run(self):
        keep_awake(True)
        set_priority(self.speed)
        log.info("scan started: %s (%s, %s%s)", self.start_dir, "+".join(self.kinds), self.speed,
                 ", by itself" if self.st.get("auto") else "")
        try:
            self._run()
        except Exception as e:
            log.exception("scan failed")
            self.st["phase"] = "failed"
            self.st["message"] = f"Something went wrong: {e}"
        finally:
            self.stop_flag = True
            try:
                store.VECS.flush()
                store.db().commit()
            except Exception:
                pass
            self.journal.clear()
            restore_priority()
            keep_awake(False)
            self.st["active"] = False
            self.st["paused"] = False
            self.st["finished"] = time.time()
            store.invalidate_stats()
            log.info("scan %s: %d of %d files, %d faces, %d could not be read, %d removed, %.0f s", self.st["phase"],
                     self.st["done"], self.st["todo"], self.st["faces"], self.st["errors"], self.st["removed"],
                     self.st["finished"] - self.st["started"])

    def _run(self):
        con = store.db()
        vid = store.remember_volume(self.drive)
        scan_no = int(time.time())
        todo_p, todo_v, todo_s, seen = [], [], [], []
        need_scene = set()
        if "photo" in self.kinds:   # photos with faces that can't be found by description yet (or not exactly yet)
            need_scene = {r[0] for r in con.execute(
                """SELECT f.id FROM files f LEFT JOIN scenes s ON s.file = f.id
                   WHERE f.vol=? AND f.kind='photo' AND f.nfaces > 0 AND (s.file IS NULL OR s.b IS NULL OR s.b <> ?)""",
                (vid, store.BODY_VER))}
            self.has_whole = {r[0] for r in con.execute(
                """SELECT s.file FROM scenes s JOIN files f ON f.id = s.file
                   WHERE f.vol=? AND s.v IS NOT NULL AND (s.b IS NULL OR s.b <> ?)""", (vid, store.BODY_VER))}
            # photos (with or without faces) that have no tidy-up fingerprint yet (duplicates + topics, from 2.4)
            self.need_look = {r[0] for r in con.execute(
                """SELECT f.id FROM files f LEFT JOIN looks l ON l.file = f.id
                   WHERE f.vol=? AND f.kind='photo' AND f.error IS NULL AND l.file IS NULL""", (vid,))}
            self.need_body = need_scene
            need_scene = need_scene | self.need_look

        if not (self.st.get("auto") and any(p.lower() == self.prefix.lower() and set(self.kinds) <= set(ks)
                                            for p, ks in store.auto_get(self.drive["serial"]))):
            store.unfinished_start(self.drive["serial"], self.prefix, self.kinds)   # (else it is looked at again anyway)

        # 1) find every photo and video, and work out which are new or changed
        for path, kind, size, mtime, low in self._walk():
            rel = path[len(self.root):]
            row = con.execute("SELECT id, size, mtime, error FROM files WHERE vol=? AND rel=?", (vid, rel)).fetchone()
            if size is None:                    # only online now: keep what is already known about it
                if row:
                    seen.append((scan_no, row[0]))
                continue
            self.st["found"] += 1
            if not row:
                row = self._moved(con, vid, rel, size, mtime)
            same = row and row[1] == size and row[2] == mtime
            if same and row[3] and not row[3].endswith(store.GAVE_UP):
                self.again.add(rel)
                same = False
            if same:
                seen.append((scan_no, row[0]))
                if row[0] in need_scene:
                    todo_s.append((self._rank(rel, low), (rel, kind, size, mtime, True, row[0])))
                if len(seen) >= 5000:
                    con.executemany("UPDATE files SET seen=? WHERE id=?", seen)
                    con.commit()
                    seen.clear()
                continue
            (todo_p if kind == "photo" else todo_v).append((self._rank(rel, low), (rel, kind, size, mtime, row is not None, None)))
            self.st["todo"] += 1
            self.st["todo_" + kind + "s"] += 1
        if seen:
            con.executemany("UPDATE files SET seen=? WHERE id=?", seen)
            con.commit()
        if self.stop_flag:
            self.st["phase"] = "stopped"
            return
        if self.no_start:
            self._lost_disk()
            return
        # photos first (quick results while videos take longer); the person's own folders before program folders;
        # then already-scanned photos that only need their describe fingerprint (quick); videos last
        self.scene_ok = True
        if todo_s or todo_p:
            try:
                log.info("describe model ready on %s", scene_model().ensure_image().device)
            except Exception:
                log.exception("describe model could not load; scanning faces only")
                self.scene_ok = False
                todo_s = []
        self.st["todo_prep"] = len(todo_s)
        self.st["todo"] += len(todo_s)      # so "% done" counts the describe preparing too
        todo =([t for _, t in sorted(todo_p, key=lambda x: x[0])] + [t for _, t in sorted(todo_s, key=lambda x: x[0])]
                + [t for _, t in sorted(todo_v, key=lambda x: x[0])])
        del todo_p, todo_v, todo_s

        # 2) look for faces in every new or changed file
        self.st["phase"] = "scanning"
        if todo:
            self.st["message"] = "Getting the face finder ready…"
            if any(t[5] is None for t in todo):
                self.st["device"] = models().device
            else:                                   # only describe fingerprints to make: no face models needed
                self.st["device"] = scene_model().ensure_image().device
            self.st["message"] = ""
            self._process(con, vid, scan_no, todo)
        if self.stop_flag:
            if self.st["phase"] != "failed":
                self.st["phase"] = "stopped"
            return

        # 3) forget files that were deleted from the disk since the last scan
        if not os.path.isdir(self.start_dir):   # (nothing was deleted: the whole disk is gone)
            self._lost_disk()
            return
        self.st["phase"] = "cleaning"
        kq = ",".join("?" * len(self.kinds))
        rows = con.execute(f"SELECT id, rel FROM files WHERE vol=? AND substr(rel, 1, ?) = ? AND kind IN ({kq}) AND "
                           "(seen IS NULL OR seen <> ?)",
                           (vid, len(self.prefix), self.prefix, *self.kinds, scan_no)).fetchall()
        gone = [r[0] for r in rows if not any(r[1].startswith(p) for p in self.walk_errors)]
        store.delete_faces_of(con, gone)
        for i in range(0, len(gone), 900):
            chunk = gone[i:i + 900]
            con.execute(f"DELETE FROM files WHERE id IN ({','.join('?' * len(chunk))})", chunk)
        stamp = store.now()
        con.execute("UPDATE volumes SET last_scan=? WHERE id=?", (stamp, vid))
        if not self.prefix and len(self.kinds) == 2:
            con.execute("UPDATE volumes SET full_scan=? WHERE id=?", (stamp, vid))
        store.auto_add(con, self.drive["serial"], self.prefix, self.kinds)   # look here again when the app opens
        con.commit()
        if gone:
            store.looks_changed()
        store.unfinished_done(self.drive["serial"], self.prefix, self.kinds)
        self.st["removed"] = len(gone)
        self.st["phase"] = "done"

    def _lost_disk(self):
        self.st["phase"] = "failed"
        self.st["message"] = ("That folder could not be opened." if os.path.isdir(self.root) else
                              "The disk was unplugged. Plug it in and press Scan again: "
                              "it will carry on from where it stopped.")

    def _moved(self, con, vid, rel, size, mtime):
        """A file not seen before may be a known one whose folder was moved or renamed: same name, size and date, and
        no longer in its old place. It keeps its faces instead of being read again. Returns its row, or None."""
        if not hasattr(self, "known"):
            self.known = {}
            for fid, old, s, m, err in con.execute("SELECT id, rel, size, mtime, error FROM files WHERE vol=?", (vid,)):
                self.known.setdefault((old.rsplit(SEP, 1)[-1], s, m), []).append((fid, old, err))
        for k, (fid, old, err) in enumerate(self.known.get((rel.rsplit(SEP, 1)[-1], size, mtime), [])):
            if not os.path.exists(self.root + old):
                self.known[(rel.rsplit(SEP, 1)[-1], size, mtime)].pop(k)
                con.execute("UPDATE files SET rel=? WHERE id=?", (rel, fid))
                con.commit()                    # at once: nothing else may wait while the counting goes on
                return fid, size, mtime, err
        return None

    def _engine_works(self):
        """After a file failed in an unexpected way: was it the file, or has the face finder itself stopped working
        (for example the graphics chip was reset)? Then every file would fail, so the scan must stop."""
        global _models
        try:
            models().analyze(np.zeros((320, 320, 3), np.uint8))
            return True
        except Exception:
            log.exception("the face models stopped working")
            with _models_lock:
                _models = None                  # loaded afresh next time
            return False

    # -------------------------------------------------- helpers that open files
    def _worker(self, wid):
        gen = self.worker_gen[wid]
        my_prio = -1
        while not self.stop_flag and self.worker_gen.get(wid) == gen:
            if self.paused or wid >= SPEEDS.get(self.speed, 2):
                time.sleep(0.3)
                continue
            if my_prio != self.prio_gen:
                my_prio = self.prio_gen
                _thread_background(self.speed != "fast")
            try:
                i, task = self.tasks.get(timeout=0.3)
            except queue.Empty:
                continue
            self.inflight[i] = [wid, self.active_time, PHOTO_LIMIT if task["kind"] == "photo" else 1800]
            self.journal.add(str(i), task["journal"])
            try:
                res = self._open(i, task)
            except Exception as e:  # never let one file stop the scan
                log.exception("file failed: %s", task["path"])
                res = {"faces": [], "taken": None, "duration": None, "error": f"unreadable ({type(e).__name__})",
                       "odd": True}
            self.journal.remove(str(i))
            if self.worker_gen.get(wid) == gen:
                res["i"] = i
                self.results.put(res)

    def _scene_of(self, img):
        """Describe fingerprint of a photo; None if it fails (the faces are still saved)."""
        if not getattr(self, "scene_ok", False):
            return None
        try:
            return scene.pack(scene_model().embed_image(img))
        except Exception:
            log.exception("describe fingerprint failed")
            return None

    def _look_of(self, img, path=None, scene_v=None):
        """Tidy-up fingerprint: (picture hash, whole-photo CLIP fingerprint, width, height). None if CLIP is not working."""
        if img is None or not getattr(self, "scene_ok", False):
            return None
        try:
            v = scene_v if scene_v is not None else scene.pack(scene_model().embed_image(img))
            hgt, wid = img.shape[:2]
            try:                                  # the real size of the file (the picture opened here may be smaller)
                with Image.open(path) as im:
                    wid, hgt = im.size
            except Exception:
                pass
            return (tidy.dhash(img), v, int(wid), int(hgt))
        except Exception:
            log.exception("tidy-up fingerprint failed")
            return None

    def _bodies_of(self, img, boxes):
        """Person-view fingerprints [(key, face size in px, packed or None)] of the faces of one photo.
        boxes: [(key, [x, y, w, h])]. Tiny faces get None: too small to tell what someone is wearing."""
        if not getattr(self, "scene_ok", False) or img is None:
            return []
        out = []
        for n, (key, box) in enumerate(sorted(boxes, key=lambda kb: -kb[1][2])):
            px = scene.face_px(box, img.shape)
            v = None
            if px >= scene.BODY_MIN_PX and n < scene.BODY_MAX_FACES:
                try:
                    e = scene_model().embed_person(img, box)
                    v = None if e is None else scene.pack(e)
                except Exception:
                    log.exception("person view failed")
            out.append((key, round(px, 1), v))
        return out

    def _open(self, i, task):
        path, kind = task["path"], task["kind"]
        if task.get("scene_fid"):        # already scanned for faces: only the describe fingerprints are missing
            img, _, _ = engine.load_photo(path, max_side=1024, want_date=False)   # enough to see clothes, quick to open
            if img is None:
                return {"faces": [], "taken": None, "duration": None, "error": None, "scene": None, "ok": False}
            if not task.get("body", True):      # only the tidy-up fingerprint is missing
                return {"faces": [], "taken": None, "duration": None, "error": None, "ok": True, "body": False,
                        "look": self._look_of(img, path)}
            sc = None if task.get("keep_scene") else self._scene_of(img)   # None keeps the one made before
            return {"faces": [], "taken": None, "duration": None, "error": None, "ok": True, "scene": sc, "body": True,
                    "bodies": self._bodies_of(img, task.get("boxes") or []),
                    "look": self._look_of(img, path, sc) if task.get("look") else None}
        m = models()
        if kind == "photo":
            img, taken, why = engine.load_photo(path, want_date=True)
            if img is None:
                return {"faces": [], "taken": taken, "duration": None, "error": why or "unreadable"}
            found = m.analyze(img)
            look = self._look_of(img, path)
            return {"faces": [(None, b, s, v, q) for b, s, v, q in found], "taken": taken, "duration": None,
                    "error": None, "scene": (look[1] if look else self._scene_of(img)) if found else None, "look": look,
                    "bodies": self._bodies_of(img, [(k, f[0]) for k, f in enumerate(found)])}
        # video
        duration, _ = engine.video_info(path)
        if duration:
            self.inflight[i][2] = max(1800, 3 * duration)
        taken = engine.video_date(path)
        kept, recent = [], []
        frames = 0
        for t, img in engine.video_frames(path, threads=VIDEO_THREADS.get(self.speed, 2),
                                          hw=task["size"] >= HW_VIDEO_MIN, should_stop=self._hold):
            frames += 1
            if duration and i in self.inflight:
                self.vprog[i] = min(t / duration, 1.0)
            for b, s, v, q in m.analyze(img):
                recent = [(rt, rv) for rt, rv in recent if t - rt <= VIDEO_DEDUP_SECONDS]
                if any(float(rv @ v) >= VIDEO_DEDUP_SIM for _, rv in recent):
                    continue  # the same face a moment ago: nothing new to learn
                recent.append((t, v))
                kept.append((round(t, 2), b, s, v, q))
        if self.stop_flag:
            return {"faces": [], "taken": taken, "duration": duration, "error": None, "stopped": True}
        if not frames:
            return {"faces": [], "taken": taken, "duration": duration, "error": "unreadable"}
        return {"faces": kept, "taken": taken, "duration": duration, "error": None}

    def _start_worker(self, wid):
        self.worker_gen[wid] = self.worker_gen.get(wid, 0) + 1
        threading.Thread(target=self._worker, args=(wid,), daemon=True, name=f"scan-{wid}").start()

    # -------------------------------------------------- main loop
    def _process(self, con, vid, scan_no, todo):
        for wid in range(max(SPEEDS.values())):
            self._start_worker(wid)
        nxt, pending = 0, set()
        last_tick = last_commit = last_power = time.time()
        awake = True
        queued = []                            # files looked at since the last save
        photo_done_t = video_done_t = 0.0      # active seconds spent on each kind
        photo_left = sum(1 for t in todo if t[1] == "photo")
        video_bytes_left = sum(t[2] for t in todo if t[1] == "video")
        video_bytes_done = 0

        while True:
            now = time.time()
            dt = min(now - last_tick, 2.0)     # (a laptop that slept for hours was not reading a file for hours)
            last_tick = now
            if awake == self.paused:           # a paused scan lets the laptop sleep
                awake = not self.paused
                keep_awake(awake)
            if not self.paused:
                self.active_time += dt
                if photo_left:
                    photo_done_t += dt
                else:
                    video_done_t += dt
            if self.stop_flag:
                break

            # battery: pause below 20% when not charging, carry on when plugged in
            if now - last_power > 10:
                last_power = now
                plugged, pct = battery()
                if not self.paused and not plugged and pct is not None and pct < LOW_BATTERY:
                    self.paused = self.auto_paused = True
                    self.st["paused"] = True
                    self.st["pause_reason"] = "battery"
                elif self.auto_paused and plugged:
                    self.resume()

            # hand out work (a few files ahead, never the whole list: memory stays small)
            while not self.paused and len(pending) < SPEEDS["fast"] + 2 and nxt < len(todo):
                rel, kind, size, mtime, _, sfid = todo[nxt]
                j = {"vol": vid, "rel": rel, "kind": kind, "size": size, "mtime": mtime}
                task = {"path": self.root + rel, "kind": kind, "size": size, "scene_fid": sfid, "journal": j}
                if sfid:
                    j["scene_fid"] = sfid
                    task["body"] = sfid in getattr(self, "need_body", ())
                    task["look"] = sfid in getattr(self, "need_look", ())
                    if task["body"]:
                        task["boxes"] = store.faces_of(sfid)
                    task["keep_scene"] = sfid in getattr(self, "has_whole", ())
                self.tasks.put((nxt, task))
                pending.add(nxt)
                nxt += 1
            if not pending and nxt >= len(todo):
                break

            try:
                res = self.results.get(timeout=0.5)
            except queue.Empty:
                res = None
                for i, (wid, started, limit) in list(self.inflight.items()):
                    if i in pending and self.active_time - started > limit:  # stuck: give up on this file
                        log.warning("gave up on %s", todo[i][0])
                        self.journal.remove(str(i))
                        self.inflight.pop(i, None)
                        self.vprog.pop(i, None)
                        self._start_worker(wid)                             # replace the stuck helper
                        res = {"i": i, "faces": [], "taken": None, "duration": None, "error": "took too long"}
                        if todo[i][5]:                                      # was only making a describe fingerprint
                            res = {"i": i, "faces": [], "taken": None, "duration": None, "error": None, "scene": None,
                                   "ok": True, "gave_up": True}             # (the photo is there, just too slow)
                        break
            if res is not None and res["i"] in pending:
                i = res["i"]
                pending.discard(i)
                self.inflight.pop(i, None)
                self.vprog.pop(i, None)
                if res.get("stopped"):
                    continue
                rel, kind, size, mtime, existed, sfid = todo[i]
                # (a video whose disk is pulled out just seems to end early)
                if (res["error"] or kind == "video" or (sfid and not res.get("ok"))) and not os.path.exists(self.root):
                    self._lost_disk()
                    self.stop_flag = True
                    break
                if res.get("odd") and not self._engine_works():
                    self.st["phase"] = "failed"
                    self.st["message"] = ("The face finder stopped working. Close Face Finder, open it again and press "
                                          "Scan: it will carry on from where it stopped.")
                    self.stop_flag = True
                    break
                if res["error"] and rel in self.again:
                    res["error"] += store.GAVE_UP
                res["scene_fid"] = sfid
                queued.append((rel, kind, size, mtime, existed, res))
                self.st["done"] += 1
                if sfid:
                    self.st["prep"] += 1
                else:
                    self.st["photos" if kind == "photo" else "videos"] += 1
                self.st["faces"] += len(res["faces"])
                self.st["errors"] += 1 if res["error"] else 0
                self.st["current"], self.st["current_pct"] = rel, None
                if kind == "photo":
                    photo_left -= 1
                else:
                    video_bytes_left -= size
                    video_bytes_done += size

            # show the file being looked at right now (the oldest one still open), and how far
            # into it when it is a video, so a long video never looks stuck
            live = sorted(list(self.inflight))
            if live and live[0] in pending:
                j = live[0]
                p = self.vprog.get(j)
                self.st["current"] = todo[j][0]
                self.st["current_pct"] = int(p * 100) if p is not None else None

            # time left: photos at the speed measured so far, videos by size
            if self.st["done"] >= 10:
                eta = 0.0
                pd = self.st["photos"] + self.st["prep"]
                if photo_left:
                    eta += photo_left * (photo_done_t / max(pd, 1))
                if video_bytes_left > 0:
                    bps = video_bytes_done / video_done_t if video_bytes_done and video_done_t > 5 else VIDEO_PRIOR_BPS
                    eta += video_bytes_left / max(bps, 1e5)
                self.st["eta"] = eta

            if queued and (time.time() - last_commit > 1.5 or len(queued) >= 300):
                self._commit(con, vid, scan_no, queued)
                queued = []
                last_commit = time.time()
        self._commit(con, vid, scan_no, queued)

    def _commit(self, con, vid, scan_no, queued):
        """Save what was found since the last save in one short go. The database is busy only for a
        moment, so searching, adding a person or adding a photo while a scan runs never has to wait."""
        if not queued:
            return
        firsts = [store.VECS.append(np.stack([f[3] for f in res["faces"]])) if res["faces"] else None
                  for *_, res in queued]
        store.VECS.flush()          # fingerprints safely on disk first...
        unpublished = []
        try:                        # ...then the database that points at them
            for (rel, kind, size, mtime, existed, res), first in zip(queued, firsts):
                unpublished += self._save(con, vid, scan_no, rel, kind, size, mtime, existed, res, first)
            con.commit()
        except BaseException:
            con.rollback()
            raise
        store.looks_changed()
        if unpublished:
            rows, face_ids, file_ids, ts, qs = zip(*unpublished)
            store.VECS.publish(rows, face_ids, file_ids, ts, qs)
        # disk totals refresh by themselves every few seconds; recounting after every save would waste time

    def _save_scene(self, con, fid, res, face_ids=None):
        """Describe fingerprints of one photo: the whole photo (None keeps an older one) and each person in it.
        Marked done only when the describe model was working, so a failed start is tried again next time."""
        con.execute("""INSERT INTO scenes(file, v, b) VALUES(?, ?, ?)
                       ON CONFLICT(file) DO UPDATE SET v=COALESCE(excluded.v, scenes.v), b=excluded.b""",
                    (fid, res.get("scene"), store.BODY_VER if getattr(self, "scene_ok", False) else None))
        rows = [(face_ids[key] if face_ids is not None else key, px, v) for key, px, v in res.get("bodies") or []]
        if rows:
            con.executemany("""INSERT INTO bodies(face, px, v) VALUES(?, ?, ?)
                               ON CONFLICT(face) DO UPDATE SET px=excluded.px, v=excluded.v""", rows)

    def _save(self, con, vid, scan_no, rel, kind, size, mtime, existed, res, first):
        if res.get("scene_fid"):    # photo already in the index: only its describe / tidy-up fingerprints are new
            if res.get("body", True) and res.get("ok", True):
                self._save_scene(con, res["scene_fid"], res)
            store.save_look(con, res["scene_fid"], res.get("look"))
            if res.get("gave_up"):  # too slow: not tried again at every scan
                con.execute("INSERT OR IGNORE INTO looks(file) VALUES(?)", (res["scene_fid"],))
            return []
        cur = con.execute(
            """INSERT INTO files(vol, rel, kind, size, mtime, taken, duration, nfaces, error, seen)
               VALUES(?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(vol, rel) DO UPDATE SET kind=excluded.kind, size=excluded.size, mtime=excluded.mtime,
               taken=excluded.taken, duration=excluded.duration, nfaces=excluded.nfaces, error=excluded.error,
               seen=excluded.seen RETURNING id""",
            (vid, rel, kind, size, mtime, res["taken"], res["duration"], len(res["faces"]), res["error"], scan_no))
        fid = cur.fetchone()[0]
        if existed:
            store.delete_faces_of(con, [fid])
        if kind == "photo":
            store.save_look(con, fid, res.get("look"))
        out = []
        if res["faces"]:
            for k,(t, b, s, v, q) in enumerate(res["faces"]):
                c = con.execute("INSERT INTO faces(file, t, x, y, w, h, score, q, row) VALUES(?,?,?,?,?,?,?,?,?)",
                                (fid, t, b[0], b[1], b[2], b[3], round(s, 3), round(q, 2), first + k))
                out.append((first + k, c.lastrowid, fid, t, q))
            if kind == "photo":      # (a changed photo's old fingerprints went with its old faces above)
                self._save_scene(con, fid, res, face_ids=[o[1] for o in out])
        return out
