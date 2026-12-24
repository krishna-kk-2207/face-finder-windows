"""Face Finder storage, all on this laptop:
- index.db (SQLite): disks, files, faces, and the people you search for
- vecs.<n>.bin: every face fingerprint, 512 bytes each, read straight from disk when searching
  (so lakhs of faces do not sit in the laptop's memory)
"""
import os
import sys
import json
import time
import shutil
import sqlite3
import logging
import threading

import numpy as np

import faces as fm
import plat

log = logging.getLogger("facefinder")

APP_NAME = "FaceFinder"
DATA_DIR = os.environ.get("FACEFINDER_DATA") or os.path.join(plat.DATA_BASE, APP_NAME)
DB_PATH = os.path.join(DATA_DIR, "index.db")
THUMB_DIR = os.path.join(DATA_DIR, "thumbs")
OV_CACHE = os.path.join(DATA_DIR, "ovcache")
JOURNAL = os.path.join(DATA_DIR, "inflight.json")
INDEX_VERSION = "2:" + fm.MODEL_TAG
SCALE = 450.0          # fingerprints are stored as whole numbers: round(value * SCALE), -127..127
ROW = fm.DIM           # bytes per stored fingerprint

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS volumes(
    id INTEGER PRIMARY KEY, serial TEXT UNIQUE NOT NULL, label TEXT, letter TEXT,
    total INTEGER, last_seen TEXT, last_scan TEXT, full_scan TEXT);
CREATE TABLE IF NOT EXISTS files(
    id INTEGER PRIMARY KEY AUTOINCREMENT, vol INTEGER NOT NULL, rel TEXT NOT NULL, kind TEXT,
    size INTEGER, mtime INTEGER, taken TEXT, duration REAL, nfaces INTEGER, error TEXT, seen INTEGER,
    UNIQUE(vol, rel));
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY AUTOINCREMENT, file INTEGER NOT NULL, t REAL,
    x REAL, y REAL, w REAL, h REAL, score REAL, q REAL, row INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS faces_file ON faces(file);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, created TEXT, used TEXT);
CREATE TABLE IF NOT EXISTS refs(
    id INTEGER PRIMARY KEY AUTOINCREMENT, person INTEGER NOT NULL, sign INTEGER NOT NULL,
    vec BLOB NOT NULL, crop BLOB, face INTEGER, created TEXT);
CREATE INDEX IF NOT EXISTS refs_person ON refs(person);
CREATE TABLE IF NOT EXISTS scenes(file INTEGER PRIMARY KEY, v BLOB);
CREATE TABLE IF NOT EXISTS bodies(face INTEGER PRIMARY KEY, px REAL, v BLOB);
CREATE TABLE IF NOT EXISTS looks(file INTEGER PRIMARY KEY, h INTEGER, v BLOB, w INTEGER, ht INTEGER);
"""
SCENE_TAG = "clip-vit-b32/1"   # = scene.MODEL_TAG; picture fingerprints of another model are thrown away
BODY_VER = 1                   # = scene.BODY_VER; scenes.b says which person-view version a photo already has

_local = threading.local()


def db():
    """One SQLite connection per thread."""
    con = getattr(_local, "con", None)
    if con is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        con = sqlite3.connect(DB_PATH, timeout=60)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("PRAGMA cache_size=-8000")       # 8 MB page cache per connection: light on memory
            con.execute("PRAGMA temp_store=MEMORY")
        except sqlite3.Error:
            con.close()                                  # (a damaged index must not stay open: it has to be moved)
            raise
        _local.con = con
    return con


def db_reset():
    """After an error, end any half-done change on this thread's connection so the next request starts clean."""
    con = getattr(_local, "con", None)
    if con is not None and con.in_transaction:
        try:
            con.rollback()
        except sqlite3.Error:
            pass


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def meta_get(k, default=None):
    r = db().execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return r[0] if r else default


def meta_set(con, k, v):
    con.execute("INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, str(v)))


_looks = {"n": 0}


def looks_version():
    """Goes up each time photos are added, changed or removed: Tidy up keeps its answers until then."""
    return _looks["n"]


def looks_changed():
    """Call after saving (never before: someone could then remember the old photos under the new number)."""
    _looks["n"] += 1


def init_db():
    """Opens the index. Returns the new name of a damaged one that had to be put aside (else None)."""
    try:
        _open_index()
        return None
    except sqlite3.DatabaseError as e:
        if getattr(e, "sqlite_errorcode", None) not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            raise                           # busy, disk full and so on: the index itself is fine
        log.exception("the index is damaged: putting it aside and starting a new one")
    if getattr(_local, "con", None) is not None:
        _local.con.close()
        _local.con = None
    aside = os.path.join(DATA_DIR, time.strftime("index.damaged-%Y%m%d-%H%M%S.db"))
    os.replace(DB_PATH, aside)
    for end in ("-wal", "-shm"):
        if os.path.exists(DB_PATH + end):
            os.replace(DB_PATH + end, aside + end)
    _open_index()
    return aside


def _open_index():
    os.makedirs(THUMB_DIR, exist_ok=True)
    con = db()
    con.executescript(SCHEMA)
    ver = meta_get("index_version")
    if ver is None:
        meta_set(con, "index_version", INDEX_VERSION)
        meta_set(con, "vec_gen", 1)
    elif ver != INDEX_VERSION:  # face model changed: old fingerprints cannot be compared with new ones
        con.executescript("DELETE FROM faces; DELETE FROM files; DELETE FROM refs; DELETE FROM people;"
                          "UPDATE volumes SET last_scan=NULL, full_scan=NULL;")
        meta_set(con, "index_version", INDEX_VERSION)
        meta_set(con, "vec_gen", int(meta_get("vec_gen", 1)) + 1)
    if not any(r[1] == "b" for r in con.execute("PRAGMA table_info(scenes)")):   # from version 2.2
        con.execute("ALTER TABLE scenes ADD COLUMN b INTEGER")
    if meta_get("scene_model") != SCENE_TAG:   # describe-search model changed: make those fingerprints again
        con.execute("DELETE FROM scenes")
        con.execute("DELETE FROM bodies")
        con.execute("DELETE FROM looks")
        meta_set(con, "scene_model", SCENE_TAG)
    if meta_get("leftovers") != "1":    # older versions left fingerprints of removed files behind: cleaned once
        con.execute("DELETE FROM scenes WHERE file NOT IN (SELECT id FROM files)")
        con.execute("DELETE FROM bodies WHERE face NOT IN (SELECT id FROM faces)")
        con.execute("DELETE FROM looks WHERE file NOT IN (SELECT id FROM files)")
        meta_set(con, "leftovers", 1)
    con.commit()
    _auto_from_old_scans(con)
    _recover_journal(con)
    _shrink(con)
    VECS.open(int(meta_get("vec_gen", 1)))
    _trim_thumbs()


def _shrink(con):
    """Give the space of removed photos back to the disk when it is a big part of the index (takes a few seconds,
    once in a long while). Runs before anything else uses the index."""
    page, pages, free = (con.execute(f"PRAGMA {p}").fetchone()[0] for p in ("page_size", "page_count", "freelist_count"))
    if free * page < 50e6 or free < 0.3 * pages or shutil.disk_usage(DATA_DIR).free < 2 * pages * page:
        return
    t0 = time.time()
    try:
        con.execute("VACUUM")
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        log.info("index made smaller: %.0f MB to %.0f MB in %.1f s", pages * page / 1e6,
                 os.path.getsize(DB_PATH) / 1e6, time.time() - t0)
    except sqlite3.OperationalError:        # no room or no time: it works just as well as it is
        log.exception("could not make the index smaller")


GAVE_UP = " (tried again)"     # ends the error of a file that failed twice: it is not opened again until it changes


def _recover_journal(con):
    """If the app was closed suddenly while reading some files (for example a broken video that crashed the video
    reader), files that were open BOTH of the last two times are skipped by the next scan. Once is no proof: it is
    usually the laptop that was switched off, not the file."""
    try:
        with open(JOURNAL, encoding="utf-8") as f:
            items = json.load(f)
    except Exception:
        return
    before = json.loads(meta_get("open_at_crash") or "[]")
    now_open = []
    for it in items.values() if isinstance(items, dict) else []:
        try:
            who = [it["vol"], it["rel"], it["size"], it["mtime"]]
            if who not in before:
                now_open.append(who)
                continue
            log.warning("skipping a file that was open at two sudden stops: %s", it["rel"])
            if it.get("scene_fid"):   # only making its fingerprints: just don't try that photo again
                con.execute("""INSERT INTO scenes(file, v, b) VALUES(?, NULL, ?)
                               ON CONFLICT(file) DO UPDATE SET b=excluded.b""", (int(it["scene_fid"]), BODY_VER))
                con.execute("INSERT OR IGNORE INTO looks(file) VALUES(?)", (int(it["scene_fid"]),))
                continue
            con.execute("""INSERT INTO files(vol, rel, kind, size, mtime, nfaces, error, seen) VALUES(?,?,?,?,?,0,?,0)
                           ON CONFLICT(vol, rel) DO UPDATE SET size=excluded.size, mtime=excluded.mtime,
                           nfaces=0, error=excluded.error""",
                        (int(it["vol"]), it["rel"], it["kind"], int(it["size"]), int(it["mtime"]),
                         "skipped: this file stopped the app" + GAVE_UP))
        except Exception:
            pass
    meta_set(con, "open_at_crash", json.dumps(now_open))
    con.commit()
    try:
        os.remove(JOURNAL)
    except OSError:
        pass


def _trim_thumbs(limit=400 * 1024 * 1024, keep=250 * 1024 * 1024):
    """Small face pictures are kept to show results fast; old ones are removed when they pass 400 MB."""
    try:
        items = []
        total = 0
        for e in os.scandir(THUMB_DIR):
            st = e.stat()
            items.append((st.st_mtime, st.st_size, e.path))
            total += st.st_size
        if total <= limit:
            return
        items.sort()
        for _, size, p in items:
            if total <= keep:
                break
            try:
                os.remove(p)
                total -= size
            except OSError:
                pass
    except OSError:
        pass


# ---------------------------------------------------------------- fingerprints file

def quantize(v):
    return np.clip(np.rint(np.asarray(v, np.float32) * SCALE), -127, 127).astype(np.int8)


class VecStore:
    """Face fingerprints in one flat file. Row r = bytes [r*512, (r+1)*512).
    The database only refers to rows that were safely written to the file first."""

    CHUNK = 16384

    def __init__(self):
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.gen = 0
        self.path = None
        self.rows = 0                                 # rows in the file
        self.face = np.zeros(0, np.int64)             # row -> face id (-1 = deleted / unused)
        self.file = np.zeros(0, np.int64)             # row -> file id
        self.t = np.zeros(0, np.float32)              # row -> seconds into a video (NaN for photos)
        self.q = np.zeros(0, np.float16)              # row -> face strength
        self._w = None

    def _file_path(self, gen):
        return os.path.join(DATA_DIR, f"vecs.{gen}.bin")

    def open(self, gen):
        with self.lock:
            self.gen = gen
            self.path = self._file_path(gen)
            for e in os.listdir(DATA_DIR):  # leftovers of an older layout
                if e.startswith("vecs.") and e.endswith(".bin") and e != os.path.basename(self.path):
                    try:
                        os.remove(os.path.join(DATA_DIR, e))
                    except OSError:
                        pass
            if not os.path.exists(self.path):
                open(self.path, "wb").close()
            size = os.path.getsize(self.path)
            self.rows = size // ROW
            if size % ROW:  # half-written last row from a sudden power cut: drop it
                with open(self.path, "r+b") as f:
                    f.truncate(self.rows * ROW)

    def load(self):
        """Read which face each row belongs to (runs once at start, in the background)."""
        try:
            self._load()
        finally:
            self.ready.set()            # even after an error: nothing may wait for this for ever

    def _load(self):
        con = db()
        n = self.rows
        face = np.full(n, -1, np.int64)
        file = np.zeros(n, np.int64)
        t = np.full(n, np.nan, np.float32)
        q = np.zeros(n, np.float16)
        bad = []
        cur = con.execute("SELECT row, id, file, t, q FROM faces")
        while True:
            part = cur.fetchmany(50000)
            if not part:
                break
            for r, fid, fl, tt, qq in part:
                if r is None or r >= n or r < 0:
                    bad.append(fl)
                    continue
                face[r] = fid
                file[r] = fl
                if tt is not None:
                    t[r] = tt
                q[r] = qq or 0
        if bad:  # faces whose fingerprint never reached the disk: rescan those files next time
            bad = list(set(bad))
            for i in range(0, len(bad), 900):
                c = bad[i:i + 900]
                qm = ",".join("?" * len(c))
                con.execute(f"DELETE FROM bodies WHERE face IN (SELECT id FROM faces WHERE file IN ({qm}))", c)
                con.execute(f"DELETE FROM faces WHERE file IN ({qm})", c)
                con.execute(f"UPDATE files SET mtime=-1 WHERE id IN ({qm})", c)
            con.commit()
        with self.lock:
            self.face, self.file, self.t, self.q = face, file, t, q
        try:  # many faces deleted since last time: rewrite the file smaller (before anything else reads it)
            total, dead = self.garbage()
            if dead > 50000 and dead > 0.25 * total:
                self.compact()
        except Exception:
            log.exception("could not make the fingerprints file smaller")

    # ---- writing (scanner thread)
    def append(self, vecs):
        """Write fingerprints; returns the first row number. Call flush() before committing the DB."""
        data = quantize(vecs)
        with self.lock:
            if self._w is None:
                self._w = open(self.path, "ab")
            first = self.rows
            self._w.write(data.tobytes())
            self.rows += len(data)
            return first

    def flush(self):
        with self.lock:
            if self._w is not None:
                self._w.flush()
                try:
                    os.fsync(self._w.fileno())
                except OSError:
                    pass

    def close_writer(self):
        with self.lock:
            if self._w is not None:
                try:
                    self._w.close()
                finally:
                    self._w = None

    def publish(self, rows, face_ids, file_ids, ts, qs):
        """Make freshly committed faces searchable."""
        with self.lock:
            n = self.rows
            if len(self.face) < n:
                grow = n - len(self.face)
                self.face = np.concatenate([self.face, np.full(grow, -1, np.int64)])
                self.file = np.concatenate([self.file, np.zeros(grow, np.int64)])
                self.t = np.concatenate([self.t, np.full(grow, np.nan, np.float32)])
                self.q = np.concatenate([self.q, np.zeros(grow, np.float16)])
            r = np.asarray(rows, np.int64)
            self.face[r] = face_ids
            self.file[r] = file_ids
            self.t[r] = [np.nan if x is None else x for x in ts]
            self.q[r] = qs

    def drop_rows(self, rows):
        with self.lock:
            r = np.asarray([x for x in rows if 0 <= x < len(self.face)], np.int64)
            if len(r):
                self.face[r] = -1

    # ---- reading
    def snapshot(self):
        with self.lock:
            n = min(len(self.face), self.rows)
            return n, self.face[:n].copy(), self.file[:n].copy(), self.t[:n].copy(), self.q[:n].copy()

    def scan_scores(self, n, R):
        """Similarity of every stored face (rows 0..n-1) to each fingerprint in R [m, 512].
        Returns [n, m] float32. Reads the file in pieces so memory stays small."""
        R = np.asarray(R, np.float32).T / SCALE
        out = np.empty((n, R.shape[1]), np.float32)
        with self.lock:
            self.flush()
            with open(self.path, "rb") as f:
                i = 0
                while i < n:
                    k = min(self.CHUNK, n - i)
                    a = np.fromfile(f, np.int8, k * ROW)
                    if a.size < k * ROW:
                        out[i:] = -1.0
                        break
                    out[i:i + k] = a.reshape(k, ROW).astype(np.float32) @ R
                    i += k
        return out

    def get(self, rows):
        """Fingerprints (unit length, float32) of some rows."""
        rows = list(rows)
        out = np.zeros((len(rows), ROW), np.float32)
        with self.lock:
            self.flush()
            with open(self.path, "rb") as f:
                for j, r in enumerate(rows):
                    f.seek(int(r) * ROW)
                    b = f.read(ROW)
                    if len(b) == ROW:
                        out[j] = np.frombuffer(b, np.int8).astype(np.float32)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out

    def garbage(self):
        with self.lock:
            n = len(self.face)
            return n, int((self.face[:n] < 0).sum())

    def compact(self):
        """Rewrite the file without deleted rows (only when nothing is scanning)."""
        con = db()
        with self.lock:
            n = min(len(self.face), self.rows)
            live = np.nonzero(self.face[:n] >= 0)[0]
            new_gen = self.gen + 1
            new_path = self._file_path(new_gen)
            self.close_writer()
            with open(self.path, "rb") as src, open(new_path, "wb") as dst:
                for i in range(0, len(live), self.CHUNK):
                    part = live[i:i + self.CHUNK]
                    for r in part:
                        src.seek(int(r) * ROW)
                        dst.write(src.read(ROW))
                dst.flush()
                os.fsync(dst.fileno())
            try:
                con.execute("BEGIN")
                con.executemany("UPDATE faces SET row=? WHERE id=?",
                                ((int(newr), int(self.face[r])) for newr, r in enumerate(live)))
                meta_set(con, "vec_gen", new_gen)
                con.commit()
            except Exception:
                con.rollback()
                try:
                    os.remove(new_path)
                except OSError:
                    pass
                raise
            old = self.path
            self.face, self.file, self.t, self.q = (self.face[live], self.file[live], self.t[live], self.q[live])
            self.gen, self.path, self.rows = new_gen, new_path, len(live)
            try:
                os.remove(old)
            except OSError:
                pass


VECS = VecStore()


def delete_faces_of(con, file_ids):
    """Remove the faces (and the describe fingerprint and small pictures) of some files (database + search)."""
    rows, faces = [], []
    ids = list(file_ids)
    for i in range(0, len(ids), 900):
        c = ids[i:i + 900]
        qm = ",".join("?" * len(c))
        for r in con.execute(f"SELECT row, id FROM faces WHERE file IN ({qm})", c):
            rows.append(r[0])
            faces.append(r[1])
        con.execute(f"DELETE FROM bodies WHERE face IN (SELECT id FROM faces WHERE file IN ({qm}))", c)
        con.execute(f"DELETE FROM faces WHERE file IN ({qm})", c)
        con.execute(f"DELETE FROM scenes WHERE file IN ({qm})", c)
        con.execute(f"DELETE FROM looks WHERE file IN ({qm})", c)
    VECS.drop_rows(rows)
    if ids:
        old = {f"p{i}.jpg" for i in ids} | {f"{i}{s}.jpg" for i in faces for s in ("", "f")}
        for name in old.intersection(os.listdir(THUMB_DIR)):
            try:
                os.remove(os.path.join(THUMB_DIR, name))
            except OSError:
                pass
    return len(rows)


_drive_cache = {"t": 0.0, "list": []}
_drive_lock = threading.Lock()


def drives(max_age=3.0):
    """Disks plugged in right now: [{letter, root, label, serial, total, free, kind, cloud}].
    root = where the disk starts (E:\\ on Windows; / or /Volumes/Photos/ on a Mac); letter is "" on a Mac."""
    with _drive_lock:
        if time.time() - _drive_cache["t"] < max_age:
            return _drive_cache["list"]
        try:
            out = plat.disks()
        except Exception:
            log.exception("could not list the disks")
            out = []
        _drive_cache.update(t=time.time(), list=out)
        return out


def root_for(serial):
    """Where a disk starts right now (None when it is not plugged in)."""
    for d in drives():
        if d["serial"] == serial:
            return d["root"]
    return None


def remember_volume(d):
    """Make sure a connected drive has a row; returns its volume id."""
    con = db()
    con.execute("""INSERT INTO volumes(serial, label, letter, total, last_seen) VALUES(?,?,?,?,?)
                   ON CONFLICT(serial) DO UPDATE SET label=excluded.label, letter=excluded.letter,
                   total=excluded.total, last_seen=excluded.last_seen""",
                (d["serial"], d["label"], d["letter"], d["total"], now()))
    con.commit()
    return con.execute("SELECT id FROM volumes WHERE serial=?", (d["serial"],)).fetchone()[0]


_stats_cache = {"t": 0.0, "v": None}


def invalidate_stats():
    _stats_cache["t"] = 0.0


def volume_stats(max_age=8.0):
    """Per known disk: how many photos, videos and faces are in the index."""
    if _stats_cache["v"] is not None and time.time() - _stats_cache["t"] < max_age:
        return _stats_cache["v"]
    con = db()
    rows = con.execute("""
        SELECT v.id, v.serial, v.label, v.letter, v.total, v.last_scan, v.full_scan,
               COALESCE(SUM(f.kind='photo'), 0), COALESCE(SUM(f.kind='video'), 0),
               COALESCE(SUM(f.nfaces), 0), COALESCE(SUM(f.error IS NOT NULL), 0)
        FROM volumes v LEFT JOIN files f ON f.vol = v.id GROUP BY v.id""").fetchall()
    out = {r[1]: {"id": r[0], "serial": r[1], "label": r[2], "letter": r[3], "total": r[4], "last_scan": r[5],
                  "full_scan": r[6], "photos": r[7], "videos": r[8], "faces": r[9], "unreadable": r[10]} for r in rows}
    _stats_cache.update(t=time.time(), v=out)
    return out


def forget_volume(serial):
    con = db()
    row = con.execute("SELECT id FROM volumes WHERE serial=?", (serial,)).fetchone()
    if not row:
        return False
    vid = row[0]
    ids = [r[0] for r in con.execute("SELECT id FROM files WHERE vol=?", (vid,))]
    delete_faces_of(con, ids)
    con.execute("DELETE FROM files WHERE vol=?", (vid,))
    con.execute("DELETE FROM volumes WHERE id=?", (vid,))
    con.execute("DELETE FROM meta WHERE k IN (?, ?)", ("unfinished:" + serial, "auto:" + serial))
    con.commit()
    looks_changed()
    invalidate_stats()
    return True


# meta "auto:<serial>" = [[folder inside the disk ("" = whole disk), [kinds]], ...]: what was scanned on that disk,
# so the app can look there again for new photos each time it opens.

def _covers(a, b):
    return a == "" or b.lower().startswith(a.lower())


def auto_get(serial):
    try:
        v = json.loads(meta_get("auto:" + serial) or "null")
    except ValueError:
        v = None
    out = []
    for e in v if isinstance(v, list) else []:
        if isinstance(e, list) and len(e) == 2 and isinstance(e[0], str) and isinstance(e[1], list):
            ks = [k for k in ("photo", "video") if k in e[1]]
            if ks:
                out.append([e[0], ks])
    return out


def auto_add(con, serial, prefix, kinds):
    """Remember a finished scan (a smaller folder already inside a remembered one is not added twice)."""
    kinds = [k for k in ("photo", "video") if k in kinds]
    cur = auto_get(serial)
    if not kinds or any(_covers(p, prefix) and set(kinds) <= set(ks) for p, ks in cur):
        return
    same = next((e for e in cur if e[0].lower() == prefix.lower()), None)
    if same:
        kinds = [k for k in ("photo", "video") if k in kinds or k in same[1]]
    cur = [e for e in cur if not (_covers(prefix, e[0]) and set(e[1]) <= set(kinds))]
    cur.append([prefix, kinds])
    meta_set(con, "auto:" + serial, json.dumps(cur[-12:]))


def auto_jobs(serial):
    """Folders to look at again on this disk: the remembered ones plus a scan that was not finished."""
    jobs = auto_get(serial)
    u = unfinished_get(serial)
    if u and u["kinds"] and not any(_covers(p, u["prefix"]) and set(u["kinds"]) <= set(ks) for p, ks in jobs):
        jobs.append([u["prefix"], u["kinds"]])
    return jobs


def _auto_from_old_scans(con):
    """Disks scanned by an older version have no "auto:" record yet: work it out from what is in the index
    (the folder all its files share, and whether it has photos and/or videos)."""
    if meta_get("auto_from_old") == "1":
        return
    for vid, serial, full in con.execute("SELECT id, serial, full_scan FROM volumes WHERE last_scan IS NOT NULL").fetchall():
        if meta_get("auto:" + serial) is not None:
            continue
        lo, hi = con.execute("SELECT min(rel), max(rel) FROM files WHERE vol=?", (vid,)).fetchone()
        if lo is None:
            continue
        n = 0
        while n < min(len(lo), len(hi)) and lo[n] == hi[n]:
            n += 1
        prefix = lo[:n][:lo[:n].rfind(os.sep) + 1]
        kinds = ["photo", "video"] if full else [k for k in ("photo", "video") if con.execute(
            "SELECT 1 FROM files WHERE vol=? AND kind=? LIMIT 1", (vid, k)).fetchone()]
        auto_add(con, serial, prefix, kinds)
    meta_set(con, "auto_from_old", "1")
    con.commit()


# ---------------------------------------------------------------- scans that did not finish
# meta "unfinished:<serial>" = {"prefix": folder inside the disk ("" = whole disk), "kinds": [...]}.
# Written when a scan starts, removed when it finishes, so a stopped or interrupted scan (app closed,
# laptop shut down) is remembered and the app can offer "Carry on scanning".

def unfinished_get(serial):
    v = meta_get("unfinished:" + serial)
    try:
        e = json.loads(v) if v else None
    except ValueError:
        return None
    if not isinstance(e, dict) or not isinstance(e.get("prefix"), str) or not isinstance(e.get("kinds"), list):
        return None
    return e


def _unfinished_put(con, serial, e):
    if e and e["kinds"]:
        meta_set(con, "unfinished:" + serial, json.dumps(e))
    else:
        con.execute("DELETE FROM meta WHERE k=?", ("unfinished:" + serial,))
    con.commit()


def unfinished_start(serial, prefix, kinds):
    e = unfinished_get(serial)
    kinds = [k for k in ("photo", "video") if k in kinds]
    if e is not None and e["prefix"] == "" and prefix:
        return                                   # a folder scan does not replace an unfinished whole-disk scan
    if e is not None and e["prefix"] == prefix:
        kinds = [k for k in ("photo", "video") if k in kinds or k in e["kinds"]]
    _unfinished_put(db(), serial, {"prefix": prefix, "kinds": kinds})


def unfinished_done(serial, prefix, kinds):
    e = unfinished_get(serial)
    if e is None or not (prefix == "" or e["prefix"].lower().startswith(prefix.lower())):
        return                                   # finished a smaller folder than the one still waiting
    e["kinds"] = [k for k in e["kinds"] if k not in kinds]
    _unfinished_put(db(), serial, e)


def file_info(file_ids):
    """Details for result cards, keyed by file id."""
    out = {}
    ids = list(file_ids)
    con = db()
    connected = {d["serial"]: d for d in drives()}
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        q = ",".join("?" * len(chunk))
        for r in con.execute(f"""SELECT f.id, f.rel, f.kind, f.taken, f.duration, v.serial, v.label, f.mtime, f.size
                                 FROM files f JOIN volumes v ON v.id = f.vol WHERE f.id IN ({q})""", chunk):
            d = connected.get(r[5])
            root = d["root"] if d else None
            out[r[0]] = {"rel": r[1], "kind": r[2], "taken": r[3], "duration": r[4], "serial": r[5],
                         "label": r[6], "letter": d["letter"] if d else None, "root": root, "mtime": r[7], "size": r[8],
                         "path": (root + r[1] if root else None)}
    return out


def file_path(file_id):
    """Full path of an indexed file right now (None when its disk is not plugged in)."""
    r = db().execute("""SELECT f.rel, f.kind, v.serial FROM files f JOIN volumes v ON v.id=f.vol
                        WHERE f.id=?""", (int(file_id),)).fetchone()
    if not r:
        return None, None
    root = root_for(r[2])
    if not root:
        return None, r[1]
    return root + r[0], r[1]


def face_row(face_id):
    """(id, file, t, x, y, w, h, row) of one indexed face."""
    return db().execute("SELECT id, file, t, x, y, w, h, row FROM faces WHERE id=?", (int(face_id),)).fetchone()


# ---------------------------------------------------------------- people you search for

def _f16(v):
    v = np.asarray(v, np.float32)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    return v.astype(np.float16).tobytes()


def people_list():
    con = db()
    out = []
    for pid, name, created, used in con.execute("SELECT id, name, created, used FROM people ORDER BY id"):
        refs = [{"id": r[0], "sign": r[1]} for r in
                con.execute("SELECT id, sign FROM refs WHERE person=? ORDER BY id", (pid,))]
        out.append({"id": pid, "name": name, "refs": refs})
    return out


def person_add(name):
    con = db()
    n = con.execute("SELECT COUNT(*) FROM people").fetchone()[0]
    cur = con.execute("INSERT INTO people(name, created) VALUES(?, ?)", ((name or "").strip()[:60] or f"Person {n + 1}", now()))
    con.commit()
    return cur.lastrowid


def person_rename(pid, name):
    name = (name or "").strip()[:60]
    if not name:
        return False
    con = db()
    con.execute("UPDATE people SET name=? WHERE id=?", (name, int(pid)))
    con.commit()
    return True


def person_delete(pid):
    con = db()
    con.execute("DELETE FROM refs WHERE person=?", (int(pid),))
    con.execute("DELETE FROM people WHERE id=?", (int(pid),))
    con.commit()


def person_exists(pid):
    return db().execute("SELECT 1 FROM people WHERE id=?", (int(pid),)).fetchone() is not None


def ref_add(pid, sign, vec, crop_jpeg, face_id=None):
    con = db()
    if face_id is not None:  # the same face marked twice: keep only the latest choice
        con.execute("DELETE FROM refs WHERE person=? AND face=?", (int(pid), int(face_id)))
    cur = con.execute("INSERT INTO refs(person, sign, vec, crop, face, created) VALUES(?,?,?,?,?,?)",
                      (int(pid), 1 if sign > 0 else -1, _f16(vec), crop_jpeg, face_id, now()))
    con.commit()
    return cur.lastrowid


def ref_remove(rid):
    con = db()
    con.execute("DELETE FROM refs WHERE id=?", (int(rid),))
    con.commit()


def ref_crop(rid):
    r = db().execute("SELECT crop FROM refs WHERE id=?", (int(rid),)).fetchone()
    return r[0] if r else None


def face_boxes(face_ids):
    """Where each face sits in its picture: {face id: [x, y, w, h] as fractions}."""
    out = {}
    ids = list(face_ids)
    con = db()
    for i in range(0, len(ids), 900):
        c = ids[i:i + 900]
        for r in con.execute(f"SELECT id, x, y, w, h FROM faces WHERE id IN ({','.join('?' * len(c))})", c):
            out[r[0]] = [round(r[1], 4), round(r[2], 4), round(r[3], 4), round(r[4], 4)]
    return out


def scene_vectors(file_ids):
    """Describe fingerprints of some photos: ({file id: [512] float32}, ids still waiting, ids that could not be read,
    ids whose person views are not made yet: those are matched by the whole photo only, a little less exactly)."""
    out, broken, rough = {}, set(), set()
    ids = list(file_ids)
    con = db()
    for i in range(0, len(ids), 900):
        c = ids[i:i + 900]
        for fid, v, b in con.execute(f"SELECT file, v, b FROM scenes WHERE file IN ({','.join('?' * len(c))})", c):
            x = np.frombuffer(v, np.float16).astype(np.float32) if v else None
            if x is not None and x.size == 512:
                out[fid] = x
                if b != BODY_VER:
                    rough.add(fid)
            else:
                broken.add(fid)
    waiting = [f for f in ids if f not in out and f not in broken]
    return out, waiting, broken, rough


def body_vectors(face_ids):
    """Person-view fingerprints: {face id: (face size in px, [512] float32 or None when too small to use)}."""
    out = {}
    ids = [int(f) for f in face_ids if f]
    con = db()
    for i in range(0, len(ids), 900):
        c = ids[i:i + 900]
        for face, px, v in con.execute(f"SELECT face, px, v FROM bodies WHERE face IN ({','.join('?' * len(c))})", c):
            x = np.frombuffer(v, np.float16).astype(np.float32) if v else None
            out[face] = (px or 0.0, x if x is not None and x.size == 512 else None)
    return out


def faces_of(file_id):
    """[(face id, [x, y, w, h])] of one photo, biggest first."""
    return [(r[0], list(r[1:])) for r in db().execute(
        "SELECT id, x, y, w, h FROM faces WHERE file=? ORDER BY w DESC", (int(file_id),))]


def others_in(items):
    """How many OTHER people are clearly in each photo (faces at least ~half the size of the matched face;
    tiny faces far in the background don't count). items: [(file id, [matched face ids])] -> {file id: n}."""
    want = {fid: set(fs) for fid, fs in items}
    sizes = {}
    con = db()
    ids = list(want)
    for i in range(0, len(ids), 900):
        c = ids[i:i + 900]
        for fid, face, w in con.execute(f"SELECT file, id, w FROM faces WHERE file IN ({','.join('?' * len(c))})", c):
            sizes.setdefault(fid, []).append((face, w or 0.0))
    out = {}
    for fid, mine in want.items():
        fl = sizes.get(fid, [])
        ref = max([w for f, w in fl if f in mine] or [0.0])
        out[fid] = sum(1 for f, w in fl if f not in mine and w >= 0.45 * ref)
    return out


def scene_counts():
    """(photos with faces, how many of them already have a describe fingerprint)."""
    r = db().execute("""SELECT COUNT(*), COUNT(s.file) FROM files f LEFT JOIN scenes s ON s.file = f.id AND s.b = ?
                        WHERE f.kind='photo' AND f.nfaces > 0""", (BODY_VER,)).fetchone()
    return r[0], r[1]


def person_vectors(pid):
    """(name, positive fingerprints [k,512], negative fingerprints [j,512]) of one person.
    Read only: a search never writes, so it never waits for a scan that is saving."""
    con = db()
    row = con.execute("SELECT name FROM people WHERE id=?", (int(pid),)).fetchone()
    if not row:
        return None
    pos, neg = [], []
    for sign, vec in con.execute("SELECT sign, vec FROM refs WHERE person=?", (int(pid),)):
        v = np.frombuffer(vec, np.float16).astype(np.float32)
        if v.size != fm.DIM:
            continue
        (pos if sign > 0 else neg).append(v / max(float(np.linalg.norm(v)), 1e-9))
    return row[0], np.array(pos, np.float32).reshape(-1, fm.DIM), np.array(neg, np.float32).reshape(-1, fm.DIM)


def save_look(con, fid, look):
    """Tidy-up fingerprint of one photo (any photo, faces or not): (picture hash, CLIP fingerprint, width, height)."""
    if look:
        con.execute("INSERT OR REPLACE INTO looks(file, h, v, w, ht) VALUES(?,?,?,?,?)", (fid, *look))


def look_rows():
    """Every photo with a tidy-up fingerprint: (file ids [n], hashes uint64 [n], fingerprints [n,512] float16, pixels [n],
    sizes [n]). Read only."""
    ids, hs, vs, px, sz = [], [], [], [], []
    for fid, h, v, w, ht, size in db().execute(
            "SELECT l.file, l.h, l.v, l.w, l.ht, f.size FROM looks l JOIN files f ON f.id = l.file WHERE l.v IS NOT NULL"):
        if not v or len(v) != 1024:
            continue
        ids.append(fid); hs.append(h & 0xFFFFFFFFFFFFFFFF); vs.append(v); px.append((w or 0) * (ht or 0)); sz.append(size or 0)
    n = len(ids)
    V = np.frombuffer(b"".join(vs), np.float16).reshape(n, 512) if n else np.zeros((0, 512), np.float16)
    return (np.array(ids, np.int64), np.array(hs, np.uint64), V, np.array(px, np.int64), np.array(sz, np.int64))


def look_counts():
    """(photos that could be read, how many already have a tidy-up fingerprint)."""
    r = db().execute("""SELECT COUNT(*), COUNT(l.file) FROM files f LEFT JOIN looks l ON l.file = f.id
                        WHERE f.kind='photo' AND f.error IS NULL""").fetchone()
    return r[0], r[1]
