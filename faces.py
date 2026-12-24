"""Face Finder face models: finds faces (front, side, tilted, small) and turns each
face into a fingerprint of 512 numbers that can be compared with other faces.

Detector: SCRFD-10G (finds faces and 5 landmarks).
Recogniser: ResNet50 trained on WebFace600K (InsightFace "buffalo_l" pack).
Both are stored in OpenVINO format with 16-bit weights (half the size, same answers).
Model licence: InsightFace models are for non-commercial use only.

Runs on the laptop's graphics chip when there is one (much faster, keeps the processor
free), else on the processor.
"""
import os
import sys
import threading

import numpy as np
import cv2
import openvino as ov

RES_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(RES_DIR, "models")
DET_FILE = "scrfd_10g.xml"
REC_FILE = "w600k_r50.xml"
MODEL_TAG = "scrfd10g+w600k_r50+flip/2"   # changes when fingerprints stop being comparable
DIM = 512

# where the eyes, nose tip and mouth corners sit in the 112x112 face picture the recogniser expects
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)

_core = None
_core_lock = threading.Lock()


def core(cache_dir=None):
    global _core
    with _core_lock:
        if _core is None:
            _core = ov.Core()
            if cache_dir:
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    _core.set_property({"CACHE_DIR": cache_dir})
                except Exception:
                    pass
        return _core


def gpu_available():
    try:
        return any(d.startswith("GPU") for d in core().available_devices)
    except Exception:
        return False


def _compile(name, shape, device, threads):
    m = core().read_model(os.path.join(MODEL_DIR, name))
    m.reshape({m.inputs[0]: shape})
    if device == "CPU":
        cfg = {"INFERENCE_NUM_THREADS": int(threads), "NUM_STREAMS": 1, "PERFORMANCE_HINT": "LATENCY"}
        try:
            return core().compile_model(m, device, cfg)
        except Exception:   # a processor type that does not take these settings (say an Apple chip): use its own
            return core().compile_model(m, device, {"PERFORMANCE_HINT": "LATENCY"})
    # low priority on the graphics chip: the screen and other apps always go first
    for cfg in ({"PERFORMANCE_HINT": "LATENCY", "MODEL_PRIORITY": "LOW", "GPU_HOST_TASK_PRIORITY": "LOW"},
                {"PERFORMANCE_HINT": "LATENCY", "MODEL_PRIORITY": "LOW"},
                {"PERFORMANCE_HINT": "LATENCY"}):
        try:
            return core().compile_model(m, device, cfg)
        except Exception:
            continue
    raise RuntimeError("could not prepare the face model")


def _nms(dets, thresh):
    x1, y1, x2, y2, sc = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = sc.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


def similarity_transform(src, dst=ARCFACE_DST):
    """Best rotation + scale + shift that moves the 5 landmarks onto the template (Umeyama)."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = src.shape[0]
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    cov = dc.T @ sc / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(cov) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    var = (sc ** 2).sum() / n
    scale = (S * d).sum() / var if var > 0 else 1.0
    M = np.zeros((2, 3), np.float64)
    M[:, :2] = scale * R
    M[:, 2] = md - scale * (R @ ms)
    return M


def align(img, kps):
    M = similarity_transform(kps)
    return cv2.warpAffine(img, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class FaceModels:
    """Detector + recogniser. Safe to share between threads (one picture at a time)."""

    # faces per recogniser call (each also mirrored: 8 pictures). One size only: a second, bigger size
    # was no faster on the laptop and needed about 280 MB more memory.
    SMALL = BIG = 4

    def __init__(self, device=None, threads=2, cache_dir=None):
        core(cache_dir)
        if device is None:
            device = "GPU" if gpu_available() else "CPU"
        try:
            self._build(device, threads)
        except Exception:
            if device == "CPU":
                raise
            device = "CPU"  # graphics chip too old or a driver problem: use the processor
            self._build(device, threads)
        self.device = device
        self.lock = threading.Lock()
        self._centers = {}

    def _build(self, device, threads):
        # the graphics chip looks at photos 960 pixels wide (finds small faces in group photos);
        # the processor uses 640 to stay quick
        self.det_size = S = 960 if device == "GPU" else 640
        self.det = _compile(DET_FILE, [1, 3, S, S], device, threads).create_infer_request()
        self.rec = {n: _compile(REC_FILE, [n * 2, 3, 112, 112], device, threads).create_infer_request()
                    for n in sorted({self.SMALL, self.BIG})}

    # -------------------------------------------------- finding faces
    def _anchor_centers(self, fh, fw, stride):
        key = (fh, fw, stride)
        c = self._centers.get(key)
        if c is None:
            c = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            c = np.stack([c, c], axis=1).reshape(-1, 2)  # 2 anchors per place
            self._centers[key] = c
        return c

    def detect(self, img, thresh=0.5, nms=0.4):
        """Boxes [N,5] (x1, y1, x2, y2, score) and landmarks [N,5,2] in image pixels."""
        S = self.det_size
        h, w = img.shape[:2]
        scale = S / max(h, w)
        nw, nh = max(1, min(S, int(round(w * scale)))), max(1, min(S, int(round(h * scale))))
        canvas = np.zeros((S, S, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (S, S), (127.5, 127.5, 127.5), swapRB=True)
        with self.lock:
            res = self.det.infer({0: blob})
            out = [np.array(res[o]) for o in self.det.model_outputs]
        boxes, kpss, scores = [], [], []
        for k, s in enumerate((8, 16, 32)):
            sc = out[k].reshape(-1)
            pos = np.where(sc >= thresh)[0]
            if not len(pos):
                continue
            ctr = self._anchor_centers(S // s, S // s, s)[pos]
            d = out[k + 3].reshape(-1, 4)[pos] * s
            b = np.stack([ctr[:, 0] - d[:, 0], ctr[:, 1] - d[:, 1], ctr[:, 0] + d[:, 2], ctr[:, 1] + d[:, 3]], -1)
            kd = out[k + 6].reshape(-1, 10)[pos] * s
            kp = np.empty((len(pos), 5, 2), np.float32)
            kp[:, :, 0] = ctr[:, None, 0] + kd[:, 0::2]
            kp[:, :, 1] = ctr[:, None, 1] + kd[:, 1::2]
            boxes.append(b)
            kpss.append(kp)
            scores.append(sc[pos])
        if not boxes:
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        boxes = np.concatenate(boxes) / scale
        kpss = np.concatenate(kpss) / scale
        scores = np.concatenate(scores)
        dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)
        keep = _nms(dets, nms)
        return dets[keep], kpss[keep]

    # -------------------------------------------------- fingerprints
    def embed(self, crops):
        """Unit-length fingerprints [N, 512] and their strength [N] (low = blurry or tiny face)
        for aligned 112x112 faces. Each face is also looked at mirrored and the two are added
        (steadier for side views)."""
        n = len(crops)
        out = np.zeros((n, DIM), np.float32)
        norms = np.zeros(n, np.float32)
        i = 0
        while i < n:
            B = self.SMALL if n - i <= self.SMALL else self.BIG
            part = list(crops[i:i + B])
            k = len(part)
            pics = part + [np.zeros((112, 112, 3), np.uint8)] * (B - k)
            pics += [p[:, ::-1] for p in pics]
            blob = cv2.dnn.blobFromImages(pics, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            r = self.rec[B]
            with self.lock:
                v = np.array(r.infer({0: blob})[r.model_outputs[0]], np.float32)
            v = v[:k] + v[B:B + k]
            nv = np.linalg.norm(v, axis=1)
            out[i:i + k] = v / np.maximum(nv, 1e-9)[:, None]
            norms[i:i + k] = nv / 2.0
            i += k
        return out, norms

    def analyze(self, img, min_face=20, thresh=0.5):
        """[(box as fractions (x, y, w, h), detector score, fingerprint [512], strength)]"""
        h, w = img.shape[:2]
        if min(h, w) < 32:
            return []
        dets, kpss = self.detect(img, thresh=thresh)
        keep = [(d, k) for d, k in zip(dets, kpss) if min(d[2] - d[0], d[3] - d[1]) >= min_face]
        if not keep:
            return []
        vecs, norms = self.embed([align(img, k) for _, k in keep])
        out = []
        for (d, _), v, q in zip(keep, vecs, norms):
            x1, y1 = max(0.0, float(d[0])), max(0.0, float(d[1]))
            x2, y2 = min(float(w), float(d[2])), min(float(h), float(d[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            out.append(((x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h), float(d[4]), v, float(q)))
        return out
