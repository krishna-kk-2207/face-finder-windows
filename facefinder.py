"""Face Finder: give it a photo of a person and it finds every photo and video of them on this
laptop and on any disk plugged into it. Everything stays on this laptop: nothing is sent to
the internet. Start it from its icon."""
import os
import sys
import json
import time
import base64
import errno
import filecmp
import shutil
import secrets
import logging
import threading
import collections
import faulthandler
import urllib.request
import socket
from logging.handlers import RotatingFileHandler
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

if sys.stdout is None:  # the packaged app has no console window
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

# a few maths helper threads are plenty (numpy otherwise starts one per core and keeps them spinning)
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import cv2

import plat
import engine
import faces as fm
import store
import scanner
import search
import scene
import tidy

APP_VERSION = "2.5"
PORT = 47823
RUNTIME = os.path.join(store.DATA_DIR, "runtime.json")
UI_FILE = os.path.join(fm.RES_DIR, "ui.html")
LOG_FILE = os.path.join(store.DATA_DIR, "facefinder.log")
CRASH_FILE = os.path.join(store.DATA_DIR, "crash.log")
LOCK_FILE = os.path.join(store.DATA_DIR, "app.lock")
MAX_UPLOAD = 40 * 1024 * 1024
IDLE_EXIT = 300              # seconds without a sign of the window (and nothing running) before the app closes itself
BYE_EXIT = 90                # the same when the window said it was closing (another window may still be open: a hidden
                             # one shows a sign of life only once a minute)
AUTO_CHECK_DELAY = 12        # seconds after opening before looking for new photos (the window opens first)
log = logging.getLogger("facefinder")


VIDEO_MIME = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".3gp": "video/mp4",
              ".webm": "video/webm"}
PHOTO_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".jfif": "image/jpeg", ".png": "image/png",
              ".webp": "image/webp", ".bmp": "image/bmp"}


def jpeg(img, quality=85):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def small_picture(path):
    """A small picture saved earlier, or None."""
    try:
        with open(path, "rb") as f:
            return f.read() or None
    except OSError:
        return None


def keep_picture(path, data):
    """Saved under another name first, so a sudden stop never leaves half a picture."""
    part = f"{path}.{threading.get_ident()}.tmp"
    try:
        with open(part, "wb") as f:
            f.write(data)
        os.replace(part, path)
    except OSError:
        pass


def same_file(a, b):
    """Is b a copy of a? Same size and date = copied earlier (copies keep the date); else compare what is inside."""
    x, y = os.stat(a), os.stat(b)
    return x.st_size == y.st_size and (abs(x.st_mtime - y.st_mtime) <= 2 or filecmp.cmp(a, b, shallow=False))


def in_photos_app(path):
    """Mac: a picture inside the Photos app's own library. Taking files out of there would break the library."""
    return ".photoslibrary" + os.sep in (path or "").lower()


def data_url(data):
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def face_crop(img, box, out=256, room=2.6):
    """Square picture centred on a face (box as fractions of the image)."""
    h, w = img.shape[:2]
    fx, fy, fw, fh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    side = int(min(max(fw, fh) * room, w, h))
    side = max(side, 8)
    cx, cy = fx + fw / 2, fy + fh / 2
    x0 = int(min(max(cx - side / 2, 0), w - side))
    y0 = int(min(max(cy - side / 2, 0), h - side))
    crop = img[y0:y0 + side, x0:x0 + side]
    interp = cv2.INTER_AREA if side > out else cv2.INTER_CUBIC
    return cv2.resize(crop, (out, out), interpolation=interp)




# ---------------------------------------------------------------- the app

class App:
    def __init__(self, port, token):
        self.port, self.token = port, token
        self.cookie = f"ff{port}"
        self.scan = None
        self.scan_queue = collections.deque()
        self.scan_lock = threading.Lock()
        self.speed = "normal"
        self.auto = False          # the scan running now is the automatic "new photos?" check
        self.copy = {"active": False, "done": 0, "total": 0, "copied": 0, "skipped": 0, "errors": 0, "dest": ""}
        self._dupes, self._dupes_key = [], None
        self.photos = collections.OrderedDict()   # photos you added: token -> faces found in it
        self.photo_lock = threading.Lock()
        self.pick_lock = threading.Lock()
        self.thumb_sem = threading.Semaphore(3)
        self.last_ping = time.time() + 60
        self.server = None
        self._sc_checked, self._sc_have = 0.0, False

    # -------------------------------------------------- faces in a photo you add
    def _find_faces(self, img):
        m = scanner.models()
        found = m.analyze(img, min_face=16)
        if found:
            return found, img
        # a close-up where the face fills the whole photo: give it some room and look harder
        h, w = img.shape[:2]
        p = int(max(h, w) * 0.35)
        padded = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        found = m.analyze(padded, min_face=16, thresh=0.35)
        if found:
            H, W = padded.shape[:2]
            out = []
            for (bx, by, bw, bh), s, v, q in found:
                x, y = (bx * W - p) / w, (by * H - p) / h
                x2, y2 = x + bw * W / w, y + bh * H / h
                x, y, x2, y2 = max(0.0, x), max(0.0, y), min(1.0, x2), min(1.0, y2)
                if x2 > x and y2 > y:
                    out.append(((x, y, x2 - x, y2 - y), s, v, q))
            if out:
                return out, img
        # a photo lying on its side
        for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
            r = cv2.rotate(img, rot)
            found = m.analyze(r, min_face=16)
            if found:
                return found, r
        return [], img

    def add_photo(self, data):
        img = engine.decode_upload(data)
        if img is None:
            return {"error": "That file is not a photo I can open. Try a JPG, PNG or iPhone HEIC photo."}
        found, img = self._find_faces(img)
        found.sort(key=lambda f: f[0][0])  # left to right
        people = store.people_list()
        known = {p["id"]: store.person_vectors(p["id"]) for p in people}
        faces, keep = [], []
        for box, s, v, q in found:
            crop = jpeg(face_crop(img, box, 200, 1.9), 88)
            keep.append((v, crop))
            match = None
            for pid, pv in known.items():
                if pv and len(pv[1]):
                    sc = float((pv[1] @ v).max())
                    if sc >= 0.52 and (match is None or sc > match["score"]):
                        match = {"id": pid, "name": pv[0], "score": round(sc, 3)}
            faces.append({"box": [round(x, 4) for x in box], "crop": data_url(crop), "clear": q >= search.Q_MIN,
                          "match": match})
        token = secrets.token_hex(8)
        with self.photo_lock:
            self.photos[token] = keep
            while len(self.photos) > 20:
                self.photos.popitem(last=False)
        prev = engine.fit(img, 1100)
        return {"photo": token, "preview": data_url(jpeg(prev, 84)), "w": prev.shape[1], "h": prev.shape[0],
                "faces": faces}

    def ref_from_photo(self, token, idx, person=None, name=None, sign=1):
        with self.photo_lock:
            faces = self.photos.get(token)
        if not faces or not (0 <= idx < len(faces)):
            return {"error": "Please add the photo again."}
        v, crop = faces[idx]
        if person is None or not store.person_exists(person):
            person = store.person_add(name)
        store.ref_add(person, sign, v, crop)
        return {"ok": True, "person": person, "people": store.people_list()}

    def ref_from_result(self, person, face_id, sign):
        if not store.person_exists(person):
            return {"error": "That person was removed."}
        row = store.face_row(face_id)
        if not row:
            return {"error": "That face is no longer in the index. Scan again."}
        v = store.VECS.get([row[7]])[0]
        crop = self.thumb(face_id, "face")
        store.ref_add(person, sign, v, crop, face_id)
        return {"ok": True, "people": store.people_list()}

    # -------------------------------------------------- search
    def search(self, person_ids, mode, kinds):
        people = []
        for pid in person_ids[:6]:
            pv = store.person_vectors(int(pid))
            if pv and len(pv[1]):
                people.append((int(pid), pv[0], pv[1], pv[2]))
        if not people:
            return {"error": "Add a photo of the person first."}
        res = search.run(people, mode, kinds)
        res["people"] = [{"id": p[0], "name": p[1]} for p in people]
        ids = [f for it in res["items"] for f in it["faces"]]
        boxes = store.face_boxes(ids)
        for it in res["items"]:
            it["boxes"] = [boxes.get(f) for f in it["faces"]]
        return res

    def describe(self, text, files, faces=None):
        """Order a person's photos by how well they fit a few typed words ("in a room", "black suit").
        faces (same order as files): the face of the searched person in each photo, so that "wearing a black suit"
        is about what THEY wear, not someone standing next to them."""
        text = " ".join(str(text or "").split())[:120]
        if not text:
            return {"error": "Type a few words about the photo."}
        face_of = dict(zip(files, faces)) if faces and len(faces) == len(files) else {}
        vecs, waiting, broken, rough = store.scene_vectors(files)
        out = {"text": text, "scores": [], "waiting": len(waiting), "unreadable": len(broken),
               "rough": len(rough), "good": scene.GOOD}
        if not vecs:
            return out
        ids = list(vecs)
        bodies = store.body_vectors(face_of.get(i) for i in ids)
        m = scanner.scene_model()
        sw = m.scores(np.stack([vecs[i] for i in ids]), text)
        px = np.zeros(len(ids), np.float32)
        sb = np.full(len(ids), np.nan, np.float32)
        have = [k for k, i in enumerate(ids) if bodies.get(face_of.get(i), (0, None))[1] is not None]
        if have:
            sb[have] = m.scores(np.stack([bodies[face_of[ids[k]]][1] for k in have]), text)
            px[have] = [bodies[face_of[ids[k]]][0] for k in have]
        sc, _ = scene.blend(sw, sb, px)
        out["good"] = round(scene.clear_line(sc), 4)
        out["scores"] = [[i, round(float(x), 4)] for i, x in zip(ids, sc)]
        return out

    # -------------------------------------------------- pictures for the screen
    def thumb(self, face_id, size="card"):
        room, out = (5.0, 360) if size == "card" else (2.6, 200)
        cache = os.path.join(store.THUMB_DIR, f"{int(face_id)}{'' if size == 'card' else 'f'}.jpg")
        data = small_picture(cache)
        if data:
            return data
        row = store.face_row(face_id)
        if not row:
            return None
        _, file_id, t, x, y, w, h, _ = row
        path, kind = store.file_path(file_id)
        if not path or not os.path.exists(path) or scanner.online_only(path):
            return None
        with self.thumb_sem:
            if kind == "photo":
                img, _, _ = engine.load_photo(path, 1600)
            else:
                img = engine.video_frame_at(path, t or 0, 1280)
            if img is None:
                return None
            data = jpeg(face_crop(img, (x, y, w, h), out, room), 84)
        keep_picture(cache, data)
        return data

    def view_photo(self, file_id):
        path, kind = store.file_path(file_id)
        if not path or kind != "photo" or not os.path.exists(path):
            return None, None
        ext = os.path.splitext(path)[1].lower()
        if ext in PHOTO_MIME and os.path.getsize(path) < 25 * 1024 * 1024:
            with open(path, "rb") as f:
                return f.read(), PHOTO_MIME[ext]
        img, _, _ = engine.load_photo(path, 2400)  # iPhone HEIC / TIFF: the screen cannot show these, so convert
        return (jpeg(img, 90), "image/jpeg") if img is not None else (None, None)

    # -------------------------------------------------- tidy up: topics and duplicates
    def _items(self, ids):
        info = store.file_info(ids)
        out = []
        for fid in ids:
            fi = info.get(fid)
            if not fi:
                continue
            out.append({"file": fid, "kind": fi["kind"], "name": fi["rel"].rsplit(os.sep, 1)[-1],
                        "folder": search._folder(fi), "taken": fi["taken"], "mtime": fi["mtime"], "size": fi["size"],
                        "disk": fi["label"] or "Disk", "serial": fi["serial"], "online": fi["root"] is not None,
                        "path": fi["path"]})
        return out

    def _tidy_state(self):
        total, ready = store.look_counts()
        sc = self.scan
        return {"photos": total, "ready": ready, "scanning": bool(sc and sc.st.get("active"))}

    def tidy_topics(self):
        st = self._tidy_state()
        if not st["ready"]:
            return {**st, "topics": []}
        res = tidy.sorted_topics(scanner.scene_model())
        return {**st, "topics": [t for t in res["topics"] if t["count"]]}

    def tidy_topic(self, key):
        res = tidy.sorted_topics(scanner.scene_model())
        ids = res["files"].get(str(key), [])
        return {"key": key, "name": tidy.TOPIC_NAMES.get(str(key), ""), "items": self._items(ids)}

    def tidy_dupes(self):
        st = self._tidy_state()
        key = store.looks_version()
        if self._dupes_key != key:
            t0 = time.time()
            self._dupes = tidy.find_duplicates()
            self._dupes_key = key
            log.info("duplicates: %d groups from %d photos in %.1f s", len(self._dupes), st["ready"], time.time() - t0)
        groups = self._dupes
        info = {it["file"]: it for it in self._items([f for g in groups for f in g["files"]])}
        disks, projects = {d["serial"]: d for d in store.drives()}, {}
        bins = {s for s, d in disks.items() if d["bin"]}
        out = []
        for g in groups:
            items = [dict(info[f], sig=sig, bin=info[f]["serial"] in bins and not in_photos_app(info[f]["path"]))
                     for f, sig in zip(g["files"], g["sigs"]) if f in info]
            if len(items) < 2:
                continue
            items.sort(key=lambda it: not it["online"])     # the copy to keep must be one that can be seen right now
            kind = "exact" if len({it["sig"] for it in items}) == 1 else "similar"
            seen = set()                                    # "twin": marked for the bin without asking
            for it in items:
                here = (it.pop("sig"), it["serial"])
                own = it["online"] and not scanner.in_project(it["path"], disks[it["serial"]], projects)
                it["twin"] = own and it["bin"] and here in seen
                if own:                                     # (a copy inside a project does not count as the one to keep)
                    seen.add(here)
                del it["path"]
            out.append({"kind": kind, "bytes": sum(it["size"] or 0 for it in items[1:]), "items": items})
        out.sort(key=lambda g: (not any(it["twin"] for it in g["items"]), g["kind"] != "exact", -len(g["items"])))
        return {**st, "groups": out, "extra": sum(len(g["items"]) - 1 for g in out),
                "bytes": sum(g["bytes"] for g in out)}

    def _why_not_bin(self, it, ids, groups, bins):
        """Last look before a photo goes to the bin: None = go ahead, else why it stays where it is."""
        path = it["path"]
        try:
            now = os.stat(path) if path else None
        except OSError:
            now = None
        if now is None:
            return "missing"
        if it["serial"] not in bins or in_photos_app(path):
            return "nobin"
        if (now.st_size, now.st_mtime_ns // 1_000_000) != (it["size"], it["mtime"]):
            return "changed"                    # edited since the last scan: maybe no longer a copy
        g = groups.get(it["file"])
        if not g:
            return "changed"
        sig = dict(zip(g["files"], g["sigs"]))  # at least one photo of each group must stay
        stay = {f: p for f in g["files"] if f not in ids for p in [store.file_path(f)[0]] if p and os.path.exists(p)}
        if not stay:
            return "last"
        twins = [p for f, p in stay.items() if sig[f] == sig[it["file"]]]
        if twins and not any(filecmp.cmp(path, p, shallow=False) for p in twins):
            return "changed"                    # called an exact copy, but it is not
        return None

    def trash(self, ids):
        """Move photos to the Recycle Bin (they can be restored from there) and forget them here."""
        items = self._items(ids)
        n = {"moved": 0, "missing": len(ids) - len(items), "failed": 0, "nobin": 0, "changed": 0, "last": 0}
        gone, left = [], set(ids)               # left: still to be moved
        groups = {f: g for g in self._dupes for f in g["files"]}
        bins = {d["serial"] for d in store.drives() if d["bin"]}
        for it in items:
            fid, path = it["file"], it["path"]
            why = self._why_not_bin(it, left, groups, bins)
            if why:
                n[why] += 1
                left.discard(fid)               # it stays, so it counts as the copy that is kept
                continue
            try:
                ok = plat.to_trash(path)
            except Exception:
                log.exception("recycle bin failed")
                ok = False
            if ok:
                n["moved"] += 1
                gone.append(fid)
            else:
                n["failed"] += 1
                left.discard(fid)
        if gone:
            con = store.db()
            store.delete_faces_of(con, gone)
            for i in range(0, len(gone), 900):
                c = gone[i:i + 900]
                con.execute(f"DELETE FROM files WHERE id IN ({','.join('?' * len(c))})", c)
            con.commit()
            fresh = self._dupes_key == store.looks_version()
            store.looks_changed()
            if fresh:                           # the groups are the same, only without these photos: no need to look again
                self._dupes_key = store.looks_version()
            store.invalidate_stats()
        return n

    def photo_thumb(self, file_id):
        """Small picture of a whole photo (photos with no face have no face thumbnail)."""
        cache = os.path.join(store.THUMB_DIR, f"p{int(file_id)}.jpg")
        data = small_picture(cache)
        if data:
            return data
        path, kind = store.file_path(file_id)
        if not path or kind != "photo" or not os.path.exists(path) or scanner.online_only(path):
            return None
        with self.thumb_sem:
            img, _, _ = engine.load_photo(path, 480)
        if img is None:
            return None
        data = jpeg(img, 82)
        keep_picture(cache, data)
        return data

    # -------------------------------------------------- scanning
    def _stop_auto(self):
        """What the person asks for comes before the automatic check: that one is stopped (what it found is saved).
        Call with scan_lock held. True when it was running."""
        s = self.scan
        if not (self.auto and s and s.st["active"]):
            return False
        self.scan_queue.clear()
        s.stop()
        s.join(30)
        again = threading.Timer(60, self.auto_check)   # the check starts over a little later
        again.daemon = True
        again.start()
        return not s.st["active"]

    def start_scan(self, serials=None, folder=None, kinds=("photo", "video")):
        with self.scan_lock:
            self._stop_auto()
            if self.scan and self.scan.st["active"]:
                return {"error": "A scan is already running. Stop it first or wait for it to finish."}
            drv = store.drives(max_age=0)
            jobs = []
            if folder:
                folder = os.path.normpath(folder)
                if not os.path.isdir(folder):
                    return {"error": "That folder does not exist."}
                key = os.path.normcase
                # the disk the folder is on: the longest matching start (on a Mac "/" and "/Volumes/Photos/" both match)
                d = max((d for d in drv if key(folder.rstrip(os.sep) + os.sep).startswith(key(d["root"]))),
                        key=lambda d: len(d["root"]), default=None)
                if d is None:
                    return {"error": "That folder is not on a disk I can scan (network folders are not supported)."}
                if key(folder.rstrip(os.sep)) == key(d["root"].rstrip(os.sep)):
                    folder = None
                jobs.append((d, folder))
            else:
                for s in serials or []:
                    d = next((d for d in drv if d["serial"] == s), None)
                    if d is not None:
                        jobs.append((d, None))
                if not jobs:
                    return {"error": "That disk is not plugged in."}
            kinds = tuple(k for k in kinds if k in ("photo", "video")) or ("photo", "video")
            self.scan_queue = collections.deque((d, f, kinds) for d, f in jobs)
            self.auto = False
            self._next_scan()
            return {"ok": True}

    def auto_check(self):
        """When the app opens: look again (gently) at every disk and folder scanned before that is plugged in,
        so new photos are found by themselves and a scan that was not finished gets finished."""
        if not self.autocheck_on():
            return
        with self.scan_lock:
            if self.scan and self.scan.st["active"]:
                return
            jobs = []
            for d in sorted(store.drives(max_age=0), key=lambda d: d["kind"] != "laptop"):
                for prefix, kinds in store.auto_jobs(d["serial"]):
                    folder = os.path.join(d["root"], prefix).rstrip(os.sep) if prefix else None
                    if folder is None or os.path.isdir(folder):
                        jobs.append((d, folder, tuple(kinds)))
            if not jobs:
                return
            log.info("checking %d scanned place(s) for new photos", len(jobs))
            self.scan_queue = collections.deque(jobs)
            self.auto = True
            self._next_scan()

    def autocheck_on(self):
        return store.meta_get("autocheck", "1") == "1"

    def _next_scan(self):
        while self.scan_queue:
            d, f, kinds = self.scan_queue.popleft()
            # a disk that waited its turn may have been unplugged, or plugged in again as another letter
            now = next((x for x in store.drives(max_age=0) if x["serial"] == d["serial"]), None)
            if now:
                break
            log.info("not scanned, no longer plugged in: %s", d["label"] or d["root"])
        else:
            return
        d, f = now, now["root"] + f[len(d["root"]):] if f else None
        self.scan = scanner.Scan(d, f, "gentle" if self.auto else self.speed, kinds)
        self.scan.st["auto"] = self.auto
        self.scan.start()
        threading.Thread(target=self._after_scan, args=(self.scan,), daemon=True).start()

    def _after_scan(self, s):
        s.join()
        with self.scan_lock:
            if s is not self.scan:
                return                          # another scan has taken its place
            if s.st["phase"] == "done" and self.scan_queue:
                self._next_scan()
            elif s.st["phase"] != "done":
                self.scan_queue.clear()

    def stop_scan(self):
        with self.scan_lock:
            self.scan_queue.clear()
            if self.scan:
                self.scan.stop()

    def pick_folder(self, title, initial=""):
        if not self.pick_lock.acquire(blocking=False):
            return {"error": "A folder window is already open. Look for it on your screen."}
        try:
            r = plat.pick_folder_dialog(title, initial)
            if r.get("error"):
                return {"error": "The folder window could not open. Please try again."}
            p = r.get("path")
            return {"path": os.path.normpath(p) if p else None}
        finally:
            self.pick_lock.release()

    # -------------------------------------------------- copy matches to a folder
    def start_copy(self, ids, dest):
        if self.copy["active"]:
            return {"error": "Already copying. Please wait for it to finish."}
        if not dest or not os.path.isdir(dest):
            return {"error": "Choose a folder to copy into."}
        self.copy = {"active": True, "done": 0, "total": len(ids), "copied": 0, "skipped": 0, "errors": 0,
                     "dest": dest, "missing": 0, "stop": False, "message": ""}
        threading.Thread(target=self._copy, args=(ids, dest), daemon=True).start()
        return {"ok": True}

    def _copy(self, ids, dest):
        st = self.copy
        part = os.path.join(dest, f"copying-{secrets.token_hex(4)}.ffpart")   # whole copies only get the real name
        try:
            for fid in ids:
                if st["stop"]:
                    break
                try:
                    path, _ = store.file_path(fid)
                    if not path or not os.path.exists(path):
                        st["missing"] += 1
                        continue
                    name = os.path.basename(path)
                    stem, ext = os.path.splitext(name)
                    target, n = os.path.join(dest, name), 2
                    same = False
                    while os.path.exists(target):
                        if same_file(path, target):
                            same = True  # already copied earlier
                            break
                        target = os.path.join(dest, f"{stem} ({n}){ext}")
                        n += 1
                    if same:
                        st["skipped"] += 1
                    else:
                        shutil.copy2(path, part)
                        os.replace(part, target)
                        st["copied"] += 1
                except Exception as e:
                    log.exception("copy failed")
                    st["errors"] += 1
                    if not os.path.isdir(dest):
                        st["message"] = "The folder you are copying to is gone. Was its disk unplugged?"
                    elif isinstance(e, OSError) and (e.errno == errno.ENOSPC or getattr(e, "winerror", 0) in (39, 112)):
                        st["message"] = "The disk you are copying to is full."
                    if st["message"]:
                        break                   # the rest would fail the same way
                finally:
                    st["done"] += 1
        finally:
            try:
                os.remove(part)
            except OSError:
                pass
            st["active"] = False

    # -------------------------------------------------- status for the screen
    def status(self):
        self.last_ping = time.time()
        drv = store.drives()
        stats = store.volume_stats()
        live = {d["serial"] for d in drv}
        sc = self.scan.st if self.scan else None
        unfinished = []
        for d in drv:
            if sc and sc["active"] and sc["serial"] == d["serial"]:
                continue
            e = store.unfinished_get(d["serial"])
            folder = os.path.join(d["root"], e["prefix"]).rstrip(os.sep) if e and e["prefix"] else None
            if e and (folder is None or os.path.isdir(folder)):   # a folder deleted since then is nothing to carry on
                unfinished.append({"serial": d["serial"], "letter": d["letter"], "label": d["label"], "kind": d["kind"],
                                   "folder": folder, "kinds": e["kinds"]})
        return {"drives": [dict(d, stats=stats.get(d["serial"])) for d in drv], "unfinished": unfinished,
                "offline": [s for k, s in stats.items() if k not in live],
                "scan": sc, "queue": [d["label"] or (f"Disk {d['letter']}:" if d["letter"] else "Disk") for d, _, _ in self.scan_queue],
                "copy": self.copy, "speed": self.speed, "ready": store.VECS.ready.is_set(),
                "autocheck": self.autocheck_on(),
                "indexed_faces": sum(s["faces"] for s in stats.values()),
                "indexed_files": sum(s["photos"] + s["videos"] for s in stats.values()),
                "vlc": bool(plat.VLC), "version": APP_VERSION, "data_dir": store.DATA_DIR, "platform": plat.NAME,
                "packaged": bool(getattr(sys, "frozen", False)), "shortcut": self.shortcut_state()}

    def shortcut_state(self):
        if not plat.SHORTCUTS:                    # Mac: the app lives in Applications and the Dock, nothing to make
            return True
        now = time.time()
        if now - self._sc_checked > 30:           # a disk check every 30 s is plenty
            self._sc_checked = now
            try:
                self._sc_have = plat.shortcut_on_desktop()
            except Exception:
                self._sc_have = False
        return self._sc_have

    def quit(self):
        self.stop_scan()
        threading.Thread(target=self.server.shutdown, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    server_version = "FaceFinder"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> App:
        return self.server.app

    def log_message(self, fmt, *args):
        pass

    # -------------------------------------------------- safety checks
    def _host_ok(self):
        return self.headers.get("Host", "") in (f"127.0.0.1:{self.app.port}", f"localhost:{self.app.port}")

    def _cookie_ok(self):
        # (read by hand: another program on this computer can leave cookies here that Python's own reader refuses)
        for c in self.headers.get("Cookie", "").split(";"):
            name, _, v = c.strip().partition("=")
            if name == self.app.cookie:
                return secrets.compare_digest(v.encode(), self.app.token.encode())
        return False

    def _post_ok(self):
        origin = self.headers.get("Origin")
        if origin and origin not in (f"http://127.0.0.1:{self.app.port}", f"http://localhost:{self.app.port}"):
            return False
        return self.headers.get("X-FF") == "1"

    # -------------------------------------------------- replies
    def _send(self, code, body=b"", ctype="application/json", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (ConnectionError, OSError):
                pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj), "application/json", {"Cache-Control": "no-store"})

    def _body(self, limit=1024 * 1024):
        n = int(self.headers.get("Content-Length") or 0)
        if n < 0 or n > limit:
            raise ValueError("too big")
        return self.rfile.read(n) if n else b""

    def _send_range(self, path, ctype):
        size = os.path.getsize(path)
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].strip().partition("-")
            try:
                if a:
                    start = int(a)
                    end = min(int(b), size - 1) if b else size - 1
                else:
                    start = max(0, size - int(b))
                code = 206
            except ValueError:
                pass
            if start > end or start >= size:
                self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
                return
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "private, max-age=3600")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionError, OSError):
            pass

    # -------------------------------------------------- GET
    def do_GET(self):
        try:
            self._get()
        except ConnectionError:         # the window no longer wanted the answer (fast scrolling, closing)
            self.close_connection = True
        except Exception:
            log.exception("GET %s", self.path)
            store.db_reset()
            self._json({"error": "Something went wrong. Please try again."}, 500)

    def _get(self):
        if not self._host_ok():
            return self._send(403, "Forbidden", "text/plain")
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/api/ping":
            ok = secrets.compare_digest(self.headers.get("X-FF-Token", ""), self.app.token)
            return self._send(200 if ok else 403, "facefinder" if ok else "no", "text/plain")
        if u.path == "/":
            if "k" in q and secrets.compare_digest(q["k"], self.app.token):
                return self._send(302, b"", "text/plain", {
                    "Location": "/", "Set-Cookie": f"{self.app.cookie}={self.app.token}; Path=/; HttpOnly; SameSite=Strict"})
            if not self._cookie_ok():
                return self._send(403, "<h2 style='font-family:sans-serif'>Please open Face Finder again from its icon.</h2>",
                                  "text/html; charset=utf-8")
            with open(UI_FILE, "rb") as f:
                html = f.read()
            return self._send(200, html, "text/html; charset=utf-8", {
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; media-src 'self'; "
                                           "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                                           "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"})
        if u.path == "/favicon.ico":
            return self._send(204, b"", "text/plain")
        if not self._cookie_ok():
            return self._json({"error": "not allowed"}, 403)

        if u.path == "/api/status":
            return self._json(self.app.status())
        if u.path == "/api/people":
            return self._json({"people": store.people_list()})
        if u.path == "/api/thumb":
            data = self.app.thumb(int(q.get("face", 0)), "face" if q.get("s") == "face" else "card")
            if data is None:
                return self._send(404, b"", "text/plain")
            return self._send(200, data, "image/jpeg", {"Cache-Control": "private, max-age=86400"})
        if u.path == "/api/pthumb":
            data = self.app.photo_thumb(int(q.get("f", 0)))
            if data is None:
                return self._send(404, b"", "text/plain")
            return self._send(200, data, "image/jpeg", {"Cache-Control": "private, max-age=86400"})
        if u.path == "/api/refcrop":
            data = store.ref_crop(int(q.get("r", 0)))
            if not data:
                return self._send(404, b"", "text/plain")
            return self._send(200, data, "image/jpeg", {"Cache-Control": "private, max-age=86400"})
        if u.path == "/api/view":
            data, ctype = self.app.view_photo(int(q.get("f", 0)))
            if data is None:
                return self._send(404, b"", "text/plain")
            return self._send(200, data, ctype, {"Cache-Control": "private, max-age=3600"})
        if u.path == "/api/video":
            path, kind = store.file_path(int(q.get("f", 0)))
            if not path or kind != "video" or not os.path.exists(path):
                return self._send(404, b"", "text/plain")
            ext = os.path.splitext(path)[1].lower()
            if ext not in VIDEO_MIME:
                return self._send(415, b"", "text/plain")
            return self._send_range(path, VIDEO_MIME[ext])
        return self._json({"error": "not found"}, 404)

    # -------------------------------------------------- POST
    def do_POST(self):
        try:
            self._post()
        except ConnectionError:
            self.close_connection = True
        except Exception:
            log.exception("POST %s", self.path)
            store.db_reset()
            self._json({"error": "Something went wrong. Please try again."}, 500)

    def _post(self):
        if not (self._host_ok() and self._cookie_ok() and self._post_ok()):
            return self._json({"error": "not allowed"}, 403)
        p = urlparse(self.path).path
        app = self.app
        if p == "/api/photo":
            return self._json(app.add_photo(self._body(MAX_UPLOAD)))
        body = json.loads(self._body() or b"{}")
        if not isinstance(body, dict):
            return self._json({"error": "bad request"}, 400)

        def num(k, default=None):
            v = body.get(k, default)
            return None if v is None else int(v)

        if p == "/api/search":
            mode = "together" if body.get("mode") == "together" else "any"
            kinds = [k for k in (body.get("kinds") or ["photo", "video"]) if k in ("photo", "video")]
            ids = [int(x) for x in (body.get("people") or [])]
            return self._json(app.search(ids, mode, kinds))
        if p == "/api/describe":
            files = [int(x) for x in (body.get("files") or [])][:search.MAX_FILES]
            faces = [int(x or 0) for x in (body.get("faces") or [])][:search.MAX_FILES]
            return self._json(app.describe(body.get("text"), files, faces))
        if p == "/api/tidy/topics":
            return self._json(app.tidy_topics())
        if p == "/api/tidy/topic":
            return self._json(app.tidy_topic(str(body.get("key", ""))))
        if p == "/api/tidy/dupes":
            return self._json(app.tidy_dupes())
        if p == "/api/trash":
            ids = [int(i) for i in body.get("files", [])][:20000]
            with app.scan_lock:
                app._stop_auto()
                if app.scan and app.scan.st["active"]:
                    return self._json({"error": "A scan is running. Please wait for it to finish, then try again."})
                return self._json(app.trash(ids))
        if p == "/api/people/add":
            return self._json(app.ref_from_photo(str(body.get("photo", "")), num("face", 0), num("person"),
                                                 str(body.get("name") or "")[:60], 1 if num("sign", 1) >= 0 else -1))
        if p == "/api/people/addface":
            return self._json(app.ref_from_result(num("person"), num("face"), 1 if num("sign", 1) >= 0 else -1))
        if p == "/api/people/remove_ref":
            store.ref_remove(num("ref"))
            return self._json({"ok": True, "people": store.people_list()})
        if p == "/api/people/rename":
            store.person_rename(num("person"), str(body.get("name") or ""))
            return self._json({"ok": True, "people": store.people_list()})
        if p == "/api/people/delete":
            store.person_delete(num("person"))
            return self._json({"ok": True, "people": store.people_list()})
        if p == "/api/scan":
            kinds = [k for k in (body.get("kinds") or ["photo", "video"]) if k in ("photo", "video")]
            serials = body.get("serials") or ([body["serial"]] if body.get("serial") else [])
            return self._json(app.start_scan([str(s) for s in serials], body.get("folder"), kinds))
        if p == "/api/scan/pause" and app.scan:
            app.scan.pause()
            return self._json({"ok": True})
        if p == "/api/scan/resume" and app.scan:
            app.scan.resume()
            return self._json({"ok": True})
        if p == "/api/scan/stop":
            app.stop_scan()
            return self._json({"ok": True})
        if p == "/api/autocheck":
            con = store.db()
            store.meta_set(con, "autocheck", "1" if body.get("on") else "0")
            con.commit()
            return self._json({"ok": True, "autocheck": app.autocheck_on()})
        if p == "/api/speed":
            if body.get("speed") in scanner.SPEEDS:
                app.speed = body["speed"]
                if app.scan and app.scan.st["active"]:
                    app.scan.set_speed(app.speed)
            return self._json({"ok": True, "speed": app.speed})
        if p == "/api/pickfolder":
            return self._json(app.pick_folder(str(body.get("title") or "Choose a folder")[:100],
                                              str(body.get("initial") or "")))
        if p == "/api/forget":
            with app.scan_lock:
                if app.scan and app.scan.st["active"] and app.scan.st["serial"] == body.get("serial") and not app._stop_auto():
                    return self._json({"error": "That disk is being scanned right now. Stop the scan first."})
                return self._json({"ok": store.forget_volume(str(body.get("serial", "")))})
        if p in ("/api/open", "/api/reveal"):
            path, kind = store.file_path(num("f", 0))
            if not path or not os.path.exists(path):
                return self._json({"error": "Plug in the disk this file is on, then try again."})
            if p == "/api/reveal":
                plat.reveal(path)
            elif kind == "video" and body.get("t") is not None and plat.VLC:
                plat.play_at(path, max(0, int(float(body["t"])) - 1))
            else:
                plat.open_file(path)
            return self._json({"ok": True})
        if p == "/api/copy":
            ids = [int(i) for i in body.get("files", [])]
            return self._json(app.start_copy(ids, body.get("dest")))
        if p == "/api/copy/stop":
            app.copy["stop"] = True
            return self._json({"ok": True})
        if p == "/api/warm":                    # the add-photo window opened: have the face models ready in time
            threading.Thread(target=scanner.models, daemon=True).start()
            return self._json({"ok": True})
        if p == "/api/bye":                     # the window is closing (if another is open, its next status call undoes this)
            app.last_ping = min(app.last_ping, time.time() - IDLE_EXIT + BYE_EXIT)
            return self._json({"ok": True})
        if p == "/api/shortcut":
            res = plat.make_shortcuts()
            app._sc_checked = 0
            return self._json(res)
        if p == "/api/privacy":
            return self._json({"ok": plat.open_privacy_settings()})
        if p == "/api/quit":
            self._json({"ok": True})
            app.quit()
            return
        return self._json({"error": "not found"}, 404)


# ------------------------------------------------------------ start-up

class Server(ThreadingHTTPServer):
    """Holds its port for itself. (Python's default lets a second program on Windows open the same
    port and quietly take some of the requests, which would mix up two copies of the app.)"""
    allow_reuse_address = os.name != "nt"   # on a Mac this only lets it restart at once; it never shares the port
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def already_running():
    try:
        with open(RUNTIME, encoding="utf-8") as f:
            info = json.load(f)
        req = urllib.request.Request(f"http://127.0.0.1:{info['port']}/api/ping",
                                     headers={"X-FF-Token": info["token"]})
        with urllib.request.urlopen(req, timeout=2) as r:
            if r.read() == b"facefinder":
                return f"http://127.0.0.1:{info['port']}/?k={info['token']}"
    except Exception:
        pass
    return None


def watchdog(app):
    """Gives memory back when idle, and closes the app once its window has been closed for a while."""
    while True:
        t0 = time.time()
        time.sleep(10)
        if time.time() - t0 > 30:               # the laptop was asleep: give the window time to say it is still there
            app.last_ping = time.time()
        s = app.scan                            # (a scan paused by hand is saved and can be carried on next time)
        busy = (s and s.st["active"] and (not s.paused or s.auto_paused)) or app.copy["active"]
        if not busy:
            scanner.release_models_if_idle()
        if not busy and time.time() - app.last_ping > IDLE_EXIT:
            log.info("window closed and nothing running: closing")
            app.quit()
            return


def auto_check_soon(app):
    """A little after opening (the window first, then the saved faces), check for new photos."""
    store.VECS.ready.wait(180)
    time.sleep(AUTO_CHECK_DELAY)
    try:
        app.auto_check()
    except Exception:
        log.exception("automatic check for new photos failed")


def take_lock():
    """Only one Face Finder may use the index at a time. Returns the lock (held until the app ends, even if it
    crashes), or None when another copy has it."""
    f = open(LOCK_FILE, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def note_crashes():
    """Whatever stops the app or one of its helpers leaves a trace: errors in the log, hard crashes in crash.log."""
    big = os.path.exists(CRASH_FILE) and os.path.getsize(CRASH_FILE) > 1_000_000
    faulthandler.enable(open(CRASH_FILE, "w" if big else "a"))
    sys.excepthook = lambda t, e, tb: log.error("the app stopped", exc_info=(t, e, tb))
    threading.excepthook = lambda a: log.error("a helper stopped", exc_info=(a.exc_type, a.exc_value, a.exc_traceback))


def main():
    os.makedirs(store.DATA_DIR, exist_ok=True)
    h = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    note_crashes()
    no_browser = "--no-browser" in sys.argv
    tell = log.info if no_browser else plat.message

    url, lock = None, take_lock()
    for _ in range(20):                 # another copy is open, just starting or just closing
        if lock or url:
            break
        time.sleep(0.5)
        url = already_running()
        lock = None if url else take_lock()
    server = None
    if lock:
        try:
            server = Server(("127.0.0.1", PORT), Handler)
        except OSError:                 # taken by another program, or by a Face Finder older than 2.5 (it has no lock)
            url = already_running()
            if not url:
                server = Server(("127.0.0.1", 0), Handler)
    if url:
        if not no_browser:
            plat.open_window(url)
        return
    if not server:
        tell("Face Finder is still busy closing. Please try again in a minute.")
        return

    if os.path.exists(RUNTIME):
        log.info("last time Face Finder was stopped suddenly (or the computer was)")
    try:
        aside = store.init_db()
    except Exception:
        log.exception("could not open the index")
        tell("Face Finder could not open its index. Is the disk full? Restart the computer and try again.\n\n"
             f"Details are in {LOG_FILE}")
        return
    if aside:
        threading.Thread(target=tell, daemon=True, args=(
            "Face Finder's index was damaged (this can happen when a computer switches off suddenly), so it starts "
            "with an empty one. Your photos are fine. Please scan again and add your people again.\n\n"
            f"The damaged index was kept: {aside}",)).start()
    token = secrets.token_urlsafe(24)
    port = server.server_address[1]
    app = App(port, token)
    app.server = server
    server.app = app
    with open(RUNTIME, "w", encoding="utf-8") as f:
        json.dump({"port": port, "token": token, "pid": os.getpid()}, f)
    url = f"http://127.0.0.1:{port}/?k={token}"
    log.info("started v%s on port %s", APP_VERSION, port)
    threading.Thread(target=store.VECS.load, daemon=True, name="load").start()
    threading.Thread(target=watchdog, args=(app,), daemon=True, name="watchdog").start()
    threading.Thread(target=auto_check_soon, args=(app,), daemon=True, name="autocheck").start()
    if not no_browser:
        plat.open_window(url)

    def serve():
        try:
            server.serve_forever(poll_interval=0.5)
        finally:
            app.stop_scan()
            if app.scan:
                app.scan.join(timeout=15)
            try:
                os.remove(RUNTIME)
            except OSError:
                pass
            log.info("closed")

    # Windows: just serve. Mac: also a Dock icon (clicking it opens the window again; Quit closes the app properly).
    plat.run_app(serve, app.quit, lambda: plat.open_window(url))


if __name__ == "__main__":
    main()
