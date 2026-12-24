"""Face Finder "describe the photo": understands what is in a picture (a room, a beach, a black dress,
a wedding, a car...) so a person's results can be narrowed down by typing a few words.

Model: OpenAI CLIP ViT-B/32 (MIT licence), stored for OpenVINO with 8-bit weights (build_assets/convert_clip.py).
Everything runs on this laptop; nothing is sent anywhere.

Every photo gets a "picture fingerprint" of 512 numbers, made once while scanning. A description typed by the
person gets a fingerprint of the same kind; photos whose fingerprint points the same way match it.
"""
import os
import re
import gzip
import html
import json
import threading
import unicodedata

import numpy as np
import cv2

import faces as fm

MODEL_TAG = "clip-vit-b32/1"     # changes when picture fingerprints stop being comparable
DIM = 512
SIZE = 224
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32) * 255.0
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32) * 255.0
SOT, EOT, CONTEXT = 49406, 49407, 77
WORDS_FILE = os.path.join(fm.MODEL_DIR, "clip_words.json.gz")


# ---------------------------------------------------------------- turning words into numbers (CLIP's own word list)

def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


# letters, single digits, other symbols (same split as CLIP; \p{L} written the way Python's re understands)
_SPLIT = re.compile(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\s\w]|_)+",
                    re.IGNORECASE)


class Tokenizer:
    def __init__(self, path=WORDS_FILE):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        self.vocab = d["vocab"]
        self.ranks = {tuple(m.split()): i for i, m in enumerate(d["merges"])}
        self.b2u = _bytes_to_unicode()
        self.cache = {}

    def _bpe(self, token):
        word = self.cache.get(token)
        if word is not None:
            return word
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = min(pairs, key=lambda p: self.ranks.get(p, 1 << 60))
            if best not in self.ranks:
                break
            a, b = best
            new, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = tuple(new)
        if len(self.cache) < 20000:
            self.cache[token] = word
        return word

    def encode(self, text):
        text = unicodedata.normalize("NFC", html.unescape(html.unescape(text or "")))
        text = re.sub(r"\s+", " ", text).strip().lower()
        ids = []
        for tok in _SPLIT.findall(text):
            tok = "".join(self.b2u[b] for b in tok.encode("utf-8"))
            ids += [self.vocab[w] for w in self._bpe(tok) if w in self.vocab]
        ids = [SOT] + ids[:CONTEXT - 2] + [EOT]
        return ids + [EOT] * (CONTEXT - len(ids))     # padding after the end mark never changes the answer


# ---------------------------------------------------------------- the model

def prepare(img):
    """BGR photo -> the 224x224 square CLIP looks at (shorter side to 224, middle part kept)."""
    h, w = img.shape[:2]
    s = SIZE / min(h, w)
    nw, nh = max(SIZE, int(round(w * s))), max(SIZE, int(round(h * s)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x, y = (nw - SIZE) // 2, (nh - SIZE) // 2
    sq = small[y:y + SIZE, x:x + SIZE, ::-1].astype(np.float32)          # BGR -> RGB
    return ((sq - MEAN) / STD).transpose(2, 0, 1)[None]


def _unit(v):
    v = np.asarray(v, np.float32).reshape(-1)
    return v / max(float(np.linalg.norm(v)), 1e-9)


# ---------------------------------------------------------------- the "person view"
# The whole photo alone can't tell WHO is wearing the black suit: other people's clothes count too, and a
# person who is small in the picture hardly counts at all. So every face also gets a fingerprint of just
# that person: a box around the face and the body below it, padded (never cut) to a square.
# Checked on 2,400 test photos: "wearing a black suit" went from mostly wrong to the top 140 right.
BODY_VER = 1          # changes when person-view fingerprints stop being comparable (= store.BODY_VER)
BODY_MIN_PX = 16      # faces narrower than this (photo seen at 1024 px) are too small to tell clothes apart
BODY_MAX_FACES = 16   # per photo: the biggest faces only (a crowd's tiny faces add nothing)
BODY_SIDE, BODY_UP, BODY_DOWN = 1.9, 0.6, 5.5    # crop size in face widths / heights (narrower lost the suit's
                                                 # shoulders and lapels in tests: "black suit" got worse)
_GREY = (104, 117, 123)   # CLIP's average colour (BGR): padding that looks like "nothing" to the model


def face_px(box, shape):
    """Face width in pixels if the photo were 1024 px on its long side (box = x, y, w, h as fractions)."""
    h, w = shape[:2]
    return float(box[2]) * w * 1024.0 / max(h, w, 1)


def person_crop(img, box):
    """The person around a face: a little above the head, down to the knees or so, shoulders and arms."""
    H, W = img.shape[:2]
    x, y, w, h = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    cx = x + w / 2
    l, r = int(max(0, cx - BODY_SIDE * w)), int(min(W, cx + BODY_SIDE * w))
    t, b = int(max(0, y - BODY_UP * h)), int(min(H, y + h + BODY_DOWN * h))
    crop = img[t:b, l:r]
    if crop.size == 0:
        return None
    ch, cw = crop.shape[:2]
    s = max(ch, cw)
    out = np.full((s, s, 3), _GREY, np.uint8)
    out[(s - ch) // 2:(s - ch) // 2 + ch, (s - cw) // 2:(s - cw) // 2 + cw] = crop
    return out


def body_weight(px):
    """How much the person view can be trusted for a face of this size: 0 when tiny, up to 0.7 from 40 px."""
    return 0.7 * np.clip((np.asarray(px, np.float32) - BODY_MIN_PX) / 24.0, 0, 1)


def _top(a):
    k = max(5, len(a) // 50)
    return float(np.sort(a)[-k:].mean())


def blend(sw, sb, px):
    """One score per photo from the whole-photo score sw and the person-view score sb (NaN = no person view).

    Each search first checks which view actually reacts to the words: clothes, glasses, a smile show up in the
    person view; a place ("outdoors", "on a stage", "with a cake") only in the whole photo. The person view counts
    only as much as it reacts, so place searches keep working exactly as before."""
    sw = np.asarray(sw, np.float32)
    sb = np.asarray(sb, np.float32)
    px = np.asarray(px, np.float32)
    has = ~np.isnan(sb) & (px >= BODY_MIN_PX)
    wq = 0.0
    if has.sum() >= 3:
        rb, rw = _top(sb[has]), _top(sw[has])
        wq = float(np.clip((rb / max(rw, 0.005) - 0.45) / 0.4, 0, 1))
    wb = np.where(has, wq * body_weight(np.where(has, px, 0)), 0.0)
    return np.where(has, wb * np.nan_to_num(sb) + (1 - wb) * sw, sw), wq


def clear_line(s):
    """Score from which a photo counts as a clear match for this search. Never below GOOD; higher when a word
    scores well on almost every photo (for example "kurta" at a function), so only the real matches pass."""
    s = np.asarray(s, np.float32)
    if len(s) < 10:
        return GOOD
    top, med = _top(s), float(np.median(s))
    return max(GOOD, min(med + 0.5 * (top - med), 0.5 * top))


# How a typed description is scored: "does the photo fit 'a photo of a person <words>' better than plain
# 'a photo of a person'?" (averaged over two phrasings). This cancels out what every photo of a person has in
# common, so only the typed words count. Above GOOD = a clear match (checked on 2,375 real photos).
TEMPLATES = ("a photo of a person {}", "a photo of {}")
BASE = ("a photo of a person", "a photo")
GOOD = 0.010


# Words people naturally type that say nothing about the picture ("photos where I am wearing a black suit"):
# left in, they water the description down so far that unrelated photos start to pass as clear matches.
_FILLER = [re.compile(p) for p in (
    r"\b(please\s+)?(show|find|get|give|search)(\s+me)?\b",
    r"\b(all\s+)?(the\s+)?(photos?|pictures?|pics?|images?|snaps?|ones?)(\s+(of|where|in\s+which|with|when|that))?\b",
    r"\b(i\s+am|i'm|im|i\s+was|i\s+have|i've|am)\b",
    r"\b(he|she|they|we)\s+(is|are|was|were)\b",
    r"\b(he's|she's|they're|we're)\b",
    r"\b(me|myself|my|mine|where|when|in\s+which)\b",
)]


def clean(text):
    """The words that describe the picture, without "photos where I am..." around them."""
    t = " ".join((text or "").lower().replace("’", "'").split()).strip(" .,!?;:")
    c = t
    for p in _FILLER:
        c = p.sub(" ", c)
    c = " ".join(c.split()).strip(" .,!?;:")
    return c or t


def phrasings(text):
    t = clean(text)
    out = [t]
    if re.search(r"\bdress(es)?\b", t):        # in Indian English "dress" means any outfit, not only a frock
        out.append(re.sub(r"\bdress(es)?\b", "clothes", t))
    return out


class SceneModel:
    """Picture side on the graphics chip when there is one; the word side (tiny work) on the processor.
    Each side is loaded only when it is first needed."""

    def __init__(self, device=None, threads=2, cache_dir=None):
        fm.core(cache_dir)
        self.want = device
        self.device = None
        self.threads = threads
        self.img = None
        self.load_lock = threading.Lock()
        self.lock = threading.Lock()
        self.text = None
        self.tok = None
        self.text_lock = threading.Lock()
        self.cache = {}

    def ensure_image(self):
        with self.load_lock:
            if self.img is None:
                device = self.want or ("GPU" if fm.gpu_available() else "CPU")
                try:
                    req = fm._compile("clip_image.xml", [1, 3, SIZE, SIZE], device, self.threads).create_infer_request()
                except Exception:
                    if device == "CPU":
                        raise
                    device = "CPU"
                    req = fm._compile("clip_image.xml", [1, 3, SIZE, SIZE], device, self.threads).create_infer_request()
                self.img, self.device = req, device
        return self

    def embed_person(self, img, box):
        """Person-view fingerprint of one face (None when the crop is empty)."""
        crop = person_crop(img, box)
        return None if crop is None else self.embed_image(crop)

    def embed_image(self, img):
        x = prepare(img)
        self.ensure_image()
        with self.lock:
            out = self.img.infer({0: x})[self.img.model_outputs[0]]
        return _unit(out)

    def embed_text(self, texts):
        with self.text_lock:
            if self.text is None:
                self.tok = Tokenizer()
                self.text = fm._compile("clip_text.xml", [1, CONTEXT], "CPU", self.threads).create_infer_request()
            out = []
            for t in texts:
                v = self.cache.get(t)
                if v is None:
                    ids = np.array([self.tok.encode(t)], np.int64)
                    v = _unit(self.text.infer({0: ids})[self.text.model_outputs[0]])
                    if len(self.cache) > 500:
                        self.cache.clear()
                    self.cache[t] = v
                out.append(v)
        return np.stack(out)

    def scores(self, M, text):
        """How well each photo fingerprint (rows of M [n, 512]) fits the description. Higher = better."""
        base = M @ self.embed_text(list(BASE)).T
        best = None
        for p in phrasings(text):
            d = ((M @ self.embed_text([t.format(p) for t in TEMPLATES]).T) - base).mean(1)
            best = d if best is None else np.maximum(best, d)
        return best


def pack(v):
    """Stored as 16-bit numbers: 1 KB per photo."""
    return _unit(v).astype(np.float16).tobytes()


def unpack(b):
    v = np.frombuffer(b, np.float16).astype(np.float32)
    return v if v.size == DIM else None
