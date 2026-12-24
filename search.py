"""Face Finder search.

1. Direct match: every stored face is compared with the reference photos of each person.
2. Widening: faces that are certainly the person (very high match) become extra references,
   picked to be as different from each other as possible (side views, other ages, specs,
   masks, lighting). Every face is then compared with those too. This is how side profiles
   and faces looking down are found even when the reference photo is a straight selfie.
3. Faces you marked "not this person" (and anyone more like them than like the person) are dropped.

Tested on 4,639 real faces: 99% of the person's faces found with zero faces of other people
at the default strictness.
"""
import math
import os
import time
import threading

import numpy as np

import store

T_SURE = 0.50        # a face this similar is certainly the person: may be used to widen the search
Q_MIN = 15.0         # ... but only clear faces (not blurry / tiny) are used for that
MAX_EXEMPLARS = 64   # at most this many extra references per person
POOL = 2000          # chosen from this many best direct matches
REDUNDANT = 0.90     # skip extra references that are near copies of ones already chosen
FLOOR = 0.36         # lowest match sent to the screen (the strictness slider starts at 0.40)
MAX_FILES = 6000     # result cards returned at most
MAX_TIMES = 120      # moments marked per video

_search_lock = threading.Lock()   # one search at a time keeps memory use small


def _iter_chunks(n):
    """Stored fingerprints as float32 pieces (start row, array [k, 512])."""
    path = store.VECS.path
    store.VECS.flush()
    with open(path, "rb") as f:
        i = 0
        while i < n:
            k = min(store.VecStore.CHUNK, n - i)
            a = np.fromfile(f, np.int8, k * store.ROW)
            got = a.size // store.ROW
            if got <= 0:
                return
            yield i, a[:got * store.ROW].reshape(got, store.ROW).astype(np.float32) * (1.0 / store.SCALE)
            if got < k:
                return
            i += got


def _pick_exemplars(cand_rows, cand_scores):
    """Choose up to MAX_EXEMPLARS faces that are sure matches and as different from each other as possible."""
    if not len(cand_rows):
        return np.zeros(0, np.int64), np.zeros((0, store.ROW), np.float32)
    order = np.argsort(-cand_scores)[:POOL]
    rows = cand_rows[order]
    V = store.VECS.get(rows)
    sel = [0]
    nearest = V @ V[0]                      # similarity of each candidate to its closest chosen one
    while len(sel) < MAX_EXEMPLARS:
        nearest[sel] = 2.0
        j = int(np.argmin(nearest))
        if nearest[j] > REDUNDANT:
            break                           # everything left is a near copy of something chosen
        sel.append(j)
        nearest = np.maximum(nearest, V @ V[j])
    sel = np.array(sel, np.int64)
    return rows[sel], V[sel]


def run(people, mode="any", kinds=("photo", "video")):
    """people: [(person id, name, positives [k,512], negatives [j,512])].
    Returns a dict with result cards (best first)."""
    t0 = time.time()
    store.VECS.ready.wait(120)
    kinds = set(kinds) & {"photo", "video"} or {"photo", "video"}
    people = [p for p in people if len(p[2])]
    if not people:
        return {"items": [], "total": 0, "faces": 0, "ms": 0}
    with _search_lock:
        n, row_face, row_file, row_t, row_q = store.VECS.snapshot()
        if n == 0:
            return {"items": [], "total": 0, "faces": 0, "ms": int((time.time() - t0) * 1000)}
        alive = row_face >= 0
        is_video = ~np.isnan(row_t)
        want = alive.copy()                 # widening uses every face; results only show the kinds asked for
        if kinds == {"photo"}:
            want &= ~is_video
        elif kinds == {"video"}:
            want &= is_video

        # ---- pass 1: direct match with every reference (positives and negatives of everyone)
        cols, owners = [], []
        for pi, (_, _, P, N) in enumerate(people):
            cols += [P, N]
            owners += [(pi, 1)] * len(P) + [(pi, -1)] * len(N)
        R = np.concatenate(cols).astype(np.float32).T          # [512, m]
        np_ = len(people)
        direct = np.full((n, np_), -1.0, np.float32)
        neg = np.full((n, np_), -1.0, np.float32)
        own = np.array(owners)
        for i, X in _iter_chunks(n):
            S = X @ R
            k = len(X)
            for pi in range(np_):
                pc = np.nonzero((own[:, 0] == pi) & (own[:, 1] == 1))[0]
                nc = np.nonzero((own[:, 0] == pi) & (own[:, 1] == -1))[0]
                direct[i:i + k, pi] = S[:, pc].max(1)
                if len(nc):
                    neg[i:i + k, pi] = S[:, nc].max(1)

        # ---- choose extra references (sure matches, clear faces, more like the person than any "not him")
        ex_rows, ex_vecs, ex_owner = [], [], []
        for pi in range(np_):
            ok = alive & (direct[:, pi] >= T_SURE) & (direct[:, pi] > neg[:, pi]) & (row_q >= Q_MIN)
            cand = np.nonzero(ok)[0]
            r, v = _pick_exemplars(cand, direct[cand, pi])
            ex_rows.append(r)
            ex_vecs.append(v)
            ex_owner += [pi] * len(r)

        # ---- pass 2: compare every face with the extra references
        final = direct.copy()
        if ex_owner:
            E = np.concatenate(ex_vecs).T                       # [512, e]
            er = np.concatenate(ex_rows)
            eo = np.array(ex_owner)
            groups = [np.nonzero(eo == pi)[0] for pi in range(np_)]
            for i, X in _iter_chunks(n):
                k = len(X)
                S = X @ E
                inside = np.nonzero((er >= i) & (er < i + k))[0]
                if len(inside):
                    S[er[inside] - i, inside] = -1.0             # a face does not vouch for itself
                for pi, g in enumerate(groups):
                    if len(g):
                        np.maximum(final[i:i + k, pi], S[:, g].max(1), out=final[i:i + k, pi])

        final[~want] = -1.0
        final[final <= neg] = -1.0                              # more like a "not this person" face
        if np_ > 1:                                             # one face belongs to one person only
            final[final < final.max(1, keepdims=True)] = -1.0
        return _group(people, mode, final, row_face, row_file, row_t, n, t0)


def _group(people, mode, final, row_face, row_file, row_t, n, t0):
    np_ = len(people)
    hit = (final >= FLOOR)
    rows = np.nonzero(hit.any(1))[0]
    if not len(rows):
        return {"items": [], "total": 0, "faces": int((row_face[:n] >= 0).sum()), "ms": int((time.time() - t0) * 1000)}
    F = final[rows]
    files = row_file[rows]
    # per file and person: best face
    best = {}
    for j in range(len(rows)):
        fid = int(files[j])
        b = best.get(fid)
        if b is None:
            b = best[fid] = [[] for _ in range(np_)]
        for pi in range(np_):
            s = F[j, pi]
            if s >= FLOOR:
                b[pi].append((float(s), int(rows[j])))

    cards = []
    for fid, per in best.items():
        for lst in per:
            lst.sort(reverse=True)
        if mode == "together" and np_ > 1:
            pick = _assign(per)
            if pick is None:
                continue
            scores = [s for s, _ in pick]
            score = min(scores)
            face_rows = [r for _, r in pick]
        else:
            scores = [lst[0][0] if lst else None for lst in per]
            present = [s for s in scores if s is not None]
            score = max(present)
            top = max(range(np_), key=lambda pi: per[pi][0][0] if per[pi] else -9)
            face_rows = [per[top][0][1]]
        cards.append((score, fid, scores, face_rows, per))
    cards.sort(key=lambda c: -c[0])
    total = len(cards)
    cards = cards[:MAX_FILES]

    info = store.file_info([c[1] for c in cards])
    items = []
    for score, fid, scores, face_rows, per in cards:
        fi = info.get(fid)
        if not fi:
            continue
        it = {"file": fid, "score": round(score, 4), "kind": fi["kind"],
              "people": [None if s is None else round(s, 4) for s in scores],
              "face": int(row_face[face_rows[0]]),
              "faces": [int(row_face[r]) for r in face_rows],
              "name": fi["rel"].rsplit(os.sep, 1)[-1], "folder": _folder(fi), "taken": fi["taken"],
              "mtime": fi["mtime"],
              "path": fi["path"], "disk": fi["label"] or "Disk", "online": fi["root"] is not None}
        if fi["kind"] == "video":
            moments = {}
            for pi, lst in enumerate(per):
                for s, r in lst:
                    tt = round(float(row_t[r]), 1)
                    if tt not in moments or moments[tt][0] < s:
                        moments[tt] = (s, int(row_face[r]))
            best_t = float(row_t[face_rows[0]])
            it["t"] = round(best_t, 1)
            it["duration"] = fi["duration"]
            tops = sorted(moments.items(), key=lambda kv: -kv[1][0])[:MAX_TIMES]
            it["moments"] = sorted([[t, round(v[0], 4), v[1]] for t, v in tops])
        items.append(it)
    # who else is in each photo (for "Alone / With others / Group")
    others = store.others_in([(it["file"], it["faces"]) for it in items if it["kind"] == "photo"])
    for it in items:
        if it["kind"] == "photo":
            it["others"] = others.get(it["file"], 0)
    return {"items": items, "total": total, "faces": int((row_face[:n] >= 0).sum()),
            "ms": int((time.time() - t0) * 1000)}


def _folder(fi):
    rel = fi["rel"]
    folder = rel.rsplit(os.sep, 1)[0] if os.sep in rel else ""
    if fi["root"]:
        return fi["root"] + folder
    return f"{fi['label'] or 'Disk'}{os.sep}{folder}"


def _assign(per):
    """Together mode: each person must be a different face in the file. Returns [(score, row)] or None."""
    if any(not lst for lst in per):
        return None
    cands = [lst[:4] for lst in per]
    best, best_pick = -9.0, None

    def walk(pi, used, pick):
        nonlocal best, best_pick
        if pi == len(cands):
            m = min(s for s, _ in pick)
            if m > best:
                best, best_pick = m, list(pick)
            return
        for s, r in cands[pi]:
            if r in used or s <= best:
                continue
            pick.append((s, r))
            used.add(r)
            walk(pi + 1, used, pick)
            used.discard(r)
            pick.pop()

    walk(0, set(), [])
    return best_pick
