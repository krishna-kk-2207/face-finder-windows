"""Tidy up: find duplicate photos and sort photos by topic. Everything runs on this computer.

Each photo gets two small fingerprints while it is scanned (store table `looks`):
  * a 64-bit picture hash (difference hash of a 9x8 grey copy): near-identical pictures have near-identical hashes;
  * the CLIP fingerprint already used by "Describe the photo" (whole picture).

Duplicates  = hashes at most a few bits apart AND CLIP fingerprints almost the same (both must agree, so two different
              screenshots of the same app, or two different selfies in the same room, are not called copies).
              "Exact copies" are only files of the same size with the same picture hash; resized or re-saved copies and
              burst shots are "look-alikes", because these two checks alone can't tell those apart.
Topics      = the CLIP fingerprint compared with a short description of each topic (zero-shot); a photo that fits no
              topic clearly goes to "Other".
"""
import threading
import time

import numpy as np
import cv2

import store

# ----------------------------------------------------------------------------------------------- picture hash
def dhash(img):
    """64-bit difference hash, stored as a signed whole number (SQLite)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v - (1 << 64) if v >= (1 << 63) else v


# ----------------------------------------------------------------------------------------------- duplicates
LIKE_BITS, LIKE_SIM = 10, 0.94       # same picture or same moment (a resized copy, burst shots, a second take)
BUCKET_MAX = 3000                    # a hash part shared by more photos than this is too common to compare on


def _pairs(hs, V):
    """(i, j), i < j, of every two photos with hashes at most LIKE_BITS apart AND almost the same CLIP fingerprint."""
    n = len(hs)
    found = np.zeros(0, np.int64)
    # Split each 64-bit hash into 4 parts of 16 bits: two hashes at most 10 bits apart... are not guaranteed to share
    # a part, so also compare on 8 parts of 8 bits (two hashes at most 7 bits apart always share one of those).
    for nparts, width in ((8, 8), (4, 16)):
        mask = np.uint64((1 << width) - 1)
        for p in range(nparts):
            key = (hs >> np.uint64(p * width)) & mask
            order = np.argsort(key, kind="stable")
            new = [found]
            for grp in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
                if len(grp) < 2 or len(grp) > BUCKET_MAX:
                    continue
                gh = hs[grp]
                near = np.triu(np.bitwise_count(gh[:, None] ^ gh[None, :]) <= LIKE_BITS, 1)
                some = np.flatnonzero(near.any(0) | near.any(1))
                if not some.size:
                    continue
                gv = V[grp[some]]
                a, b = np.nonzero(near[np.ix_(some, some)] & (gv @ gv.T >= LIKE_SIM))
                i, j = grp[some[a]], grp[some[b]]
                new.append(np.minimum(i, j) * n + np.maximum(i, j))
            found = np.sort(np.concatenate(new))        # each pair once (np.unique is many times slower here)
            found = found[np.diff(found, prepend=-1) > 0]
    return found // n, found % n


def find_duplicates():
    """Groups of photos that are copies or near-copies of each other, biggest groups first.
    Each group: {"files": [ids, best copy first], "sigs": [(file size, picture hash) of each]}. Every photo in a group
    was compared with the best copy itself, so a chain of small changes never puts two different pictures together."""
    ids, hs, V, px, sz = store.look_rows()
    n = len(ids)
    if n < 2:
        return []
    i, j = _pairs(hs, V.astype(np.float32))
    src, dst = np.concatenate([i, j]), np.concatenate([j, i])
    order = np.argsort(src, kind="stable")
    dst, start = dst[order], np.searchsorted(src[order], np.arange(n + 1))
    best = np.lexsort((-sz, -px))                                   # best copy = most pixels, then biggest file
    place = np.empty(n, np.int64)
    place[best] = np.arange(n)
    taken = np.zeros(n, bool)
    out = []
    for h in best[start[best + 1] > start[best]]:
        near = dst[start[h]:start[h + 1]]
        near = near[~taken[near]]
        if taken[h] or not near.size:
            continue
        members = [h, *near[np.argsort(place[near])]]
        taken[members] = True
        out.append({"files": [int(ids[m]) for m in members], "sigs": [(int(sz[m]), int(hs[m])) for m in members]})
    out.sort(key=lambda g: -len(g["files"]))
    return out


# ----------------------------------------------------------------------------------------------- topics
# (key, name shown, descriptions). Several descriptions per topic; the best one counts.
TOPICS = [
    ("selfie", "Selfies", ["a selfie", "a close-up selfie of a person holding the phone", "a selfie of two friends"]),
    ("people", "People & groups", ["a photo of a group of people", "a family photo", "a portrait photo of a person",
                                    "people at a party"]),
    ("event", "Weddings & functions", ["a wedding ceremony", "an Indian wedding", "people on a stage at a function",
                                        "a birthday party with a cake", "a festival celebration with lights"]),
    ("food", "Food", ["a photo of food", "a plate of food", "a dish on a table", "spices in bowls", "a drink in a glass"]),
    ("travel", "Travel & places", ["a landscape photo", "a famous building or monument", "a beach", "mountains",
                                    "a city street", "a view from a car or train window"]),
    ("nature", "Nature & plants", ["flowers", "trees and plants", "a sunset sky"]),
    ("animal", "Pets & animals", ["a dog", "a cat", "an animal", "a bird", "a cow"]),
    ("shop", "Shop & products", ["products on a shop shelf", "packets of a product", "a product photo",
                                  "the inside of a shop or store", "a factory or machine"]),
    ("vehicle", "Vehicles", ["a car", "a motorbike", "a vehicle on the road"]),
    ("screenshot", "Screenshots", ["a screenshot of a phone screen", "a screenshot of a computer screen",
                                    "a screenshot of a chat app", "a screenshot of a website"]),
    ("document", "Documents & bills", ["a photo of a document", "a receipt or bill", "a printed page with text",
                                        "an ID card", "a handwritten note", "a form on paper"]),
    ("meme", "Memes & graphics", ["a meme with text", "a poster or graphic design", "a greeting card image",
                                   "a cartoon or illustration"]),
]
TOPIC_NAMES = dict([(k, n) for k, n, _ in TOPICS] + [("other", "Other")])
SURE = 0.30          # the winning topic's share (softmax over topics); below this the photo goes to "Other"

_cache = {"key": None, "topic": None}
_lock = threading.Lock()


def _topic_matrix(model):
    rows, owner = [], []
    for t, (_, _, descs) in enumerate(TOPICS):
        for d in descs:
            rows.append(d if d.startswith(("a photo", "a screenshot", "a selfie")) else f"a photo of {d}")
            owner.append(t)
    return model.embed_text(rows), np.array(owner)


def topics_of(V, model):
    """Topic key for each fingerprint row of V [n,512] (float)."""
    T, owner = _topic_matrix(model)
    s = V @ T.T                                                     # [n, descriptions]
    per = np.full((len(V), len(TOPICS)), -9.0, np.float32)
    for t in range(len(TOPICS)):
        per[:, t] = s[:, owner == t].max(1)
    z = 100.0 * per
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    best = p.argmax(1)
    keys = np.array([k for k, _, _ in TOPICS] + ["other"])
    best = np.where(p[np.arange(len(V)), best] >= SURE, best, len(TOPICS))
    return keys[best], p.max(1)


def sorted_topics(model):
    """{"topics": [{key, name, count}], "files": {key: [file ids, surest first]}} for every photo with a fingerprint.
    Kept in memory until photos are added, changed or removed."""
    key = store.looks_version()
    with _lock:
        if _cache["key"] == key:
            return _cache["topic"]
    ids, hs, V, px, sz = store.look_rows()
    files = {}
    if len(ids):
        keys, conf = [], []
        for i in range(0, len(ids), 4096):
            k, c = topics_of(V[i:i + 4096].astype(np.float32), model)
            keys.append(k); conf.append(c)
        keys, conf = np.concatenate(keys), np.concatenate(conf)
        for k in TOPIC_NAMES:
            sel = np.flatnonzero(keys == k)
            files[k] = [int(ids[i]) for i in sel[np.argsort(-conf[sel])]]
    res = {"topics": [{"key": k, "name": TOPIC_NAMES[k], "count": len(files.get(k, [])),
                       "cover": (files.get(k) or [None])[0]} for k in TOPIC_NAMES],
           "files": files, "total": int(len(ids)), "t": time.time()}
    with _lock:
        _cache["key"], _cache["topic"] = key, res
    return res
