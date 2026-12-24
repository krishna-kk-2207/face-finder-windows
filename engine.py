"""Face Finder media: opens photos and videos (no extra programs needed) and gives
back upright pictures small enough to look for faces in."""
import io
import os
import sys
import struct
import datetime
import threading

import numpy as np
import cv2
from PIL import Image, ImageOps

try:
    import pillow_heif  # iPhone HEIC photos

    pillow_heif.register_heif_opener()
except Exception:  # the app still works for every other format
    pass

Image.MAX_IMAGE_PIXELS = 200_000_000

PHOTO_EXT = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
HEIF_EXT = {".heic", ".heif"}
JPEG_EXT = {".jpg", ".jpeg", ".jfif"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".3gp", ".avi", ".mkv", ".wmv", ".mts", ".m2ts",
             ".mpg", ".mpeg", ".webm", ".flv", ".vob"}
MP4_EXT = {".mp4", ".mov", ".m4v", ".3gp"}

PHOTO_MAX_SIDE = 1920      # photos are shrunk to this before looking for faces
VIDEO_MAX_SIDE = 1280      # video frames are shrunk to this
VIDEO_STEP = 1.0           # look at one frame every second of video
HUGE_PIXELS = 40_000_000   # bigger photos are opened one at a time (they need a lot of memory)
MAX_PIXELS = 180_000_000   # bigger than this is a scan of a poster, not a photo: skipped

_huge = threading.Semaphore(1)


def media_kind(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in PHOTO_EXT:
        return "photo"
    if ext in VIDEO_EXT:
        return "video"
    return None


def fit(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img


def _pil_to_bgr(im, max_side):
    try:
        im.draft("RGB", (max_side, max_side))  # JPEG: decode at a smaller size straight away
    except Exception:
        pass
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.BILINEAR, reducing_gap=2.0)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def _reduce_flag(w, h, max_side):
    for k, flag in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if max(w, h) / k >= max_side:
            return flag
    return cv2.IMREAD_COLOR


def _exif_date(im):
    try:
        ex = im.getexif()
        v = None
        try:
            v = ex.get_ifd(0x8769).get(36867)  # DateTimeOriginal
        except Exception:
            pass
        v = v or ex.get(306)  # DateTime
        if v:
            v = str(v).strip().replace("\x00", "")
            d = datetime.datetime.strptime(v[:19], "%Y:%m:%d %H:%M:%S")
            if 1990 <= d.year <= 2100:
                return d.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass
    return None


def load_photo(path, max_side=PHOTO_MAX_SIDE, want_date=False):
    """Open a photo (any common format incl. iPhone HEIC), upright, at most max_side pixels.
    Returns (image or None, date taken or None, reason when it could not be opened)."""
    ext = os.path.splitext(path)[1].lower()
    try:
        im = Image.open(path)
    except Image.DecompressionBombError:
        return None, None, "too large"
    except Exception:
        im = None
    taken = None
    try:
        if im is not None:
            w, h = im.size
            if want_date:
                taken = _exif_date(im)
            if w * h > MAX_PIXELS:
                return None, taken, "too large"
            if ext in HEIF_EXT or (ext not in JPEG_EXT and im.format in ("MPO",)):
                with _huge if w * h > HUGE_PIXELS else _null:
                    return _pil_to_bgr(im, max_side), taken, None
            flag = _reduce_flag(w, h, max_side) if ext in JPEG_EXT or im.format == "JPEG" else cv2.IMREAD_COLOR
            big = w * h > HUGE_PIXELS and flag == cv2.IMREAD_COLOR
        else:
            flag, big = cv2.IMREAD_COLOR, False
        with _huge if big else _null:
            img = cv2.imdecode(np.fromfile(path, np.uint8), flag)
            if img is None and im is not None:
                return _pil_to_bgr(im, max_side), taken, None  # odd formats OpenCV cannot read
        if img is None:
            return None, taken, "unreadable"
        return fit(img, max_side), taken, None
    except MemoryError:
        return None, taken, "too large"
    except Exception as e:
        return None, taken, f"unreadable ({type(e).__name__})"
    finally:
        if im is not None:
            try:
                im.close()
            except Exception:
                pass


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_null = _Null()


def decode_upload(data, max_side=PHOTO_MAX_SIDE):
    """Open a photo that was pasted or dropped into the app (raw bytes)."""
    img = None
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.size[0] * im.size[1] > MAX_PIXELS:
                return None
            img = _pil_to_bgr(im, max_side)
    except Image.DecompressionBombError:
        return None
    except Exception:
        try:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                img = fit(img, max_side)
        except Exception:
            img = None
    return img


# ---------------------------------------------------------------- videos

def video_date(path):
    """Recording date stored inside MP4 / MOV / 3GP files (local time), or None."""
    if os.path.splitext(path)[1].lower() not in MP4_EXT:
        return None
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            end = f.tell()

            def boxes(start, stop):
                pos = start
                while pos + 8 <= stop:
                    f.seek(pos)
                    hdr = f.read(8)
                    if len(hdr) < 8:
                        return
                    size, typ = struct.unpack(">I4s", hdr)
                    head = 8
                    if size == 1:
                        size = struct.unpack(">Q", f.read(8))[0]
                        head = 16
                    elif size == 0:
                        size = stop - pos
                    if size < head:
                        return
                    yield pos, size, typ, head
                    pos += size

            for pos, size, typ, head in boxes(0, end):
                if typ == b"moov":
                    for p2, s2, t2, h2 in boxes(pos + head, pos + size):
                        if t2 == b"mvhd":
                            f.seek(p2 + h2)
                            ver = f.read(4)[0]
                            raw = f.read(8 if ver == 1 else 4)
                            secs = struct.unpack(">Q" if ver == 1 else ">I", raw)[0] - 2082844800
                            if secs <= 0:
                                return None
                            d = datetime.datetime.fromtimestamp(secs)  # stored in UTC, shown in local time
                            if 1990 <= d.year <= 2100:
                                return d.strftime("%Y-%m-%d %H:%M:%S")
                            return None
                    return None
    except Exception:
        pass
    return None


def _open_video(path, hw, threads):
    params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY if hw else cv2.VIDEO_ACCELERATION_NONE,
              cv2.CAP_PROP_N_THREADS, int(max(1, threads))]
    try:
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, params)
    except Exception:
        return None
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def video_info(path):
    """(seconds long, frames per second) or (None, None)."""
    cap = _open_video(path, False, 1)
    if cap is None:
        return None, None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = fps if 0 < fps < 1000 else None
        dur = n / fps if fps and n > 0 else None
        return dur, fps
    finally:
        cap.release()


def video_frames(path, step=VIDEO_STEP, max_side=VIDEO_MAX_SIDE, threads=1, hw=True, should_stop=None):
    """Yield (seconds, frame) for one frame every `step` seconds. Uses the graphics chip to
    decode when it can (much lighter on the processor) and falls back to the processor."""
    for attempt_hw in ((True, False) if hw else (False,)):
        cap = _open_video(path, attempt_hw, threads)
        if cap is None:
            continue
        got_any = False
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 0 < fps < 1000 else 30.0
            idx, next_t, misses = 0, 0.0, 0
            while True:
                if should_stop and should_stop():
                    return
                if not cap.grab():
                    break
                t = idx / fps
                idx += 1
                if t + 1e-6 < next_t:
                    continue
                ok, img = cap.retrieve()
                if not ok or img is None:
                    misses += 1
                    if not got_any and misses >= 3:
                        break  # this decoder cannot read the file: try the other one
                    continue
                got_any = True
                next_t = t + step
                yield t, fit(img, max_side)
        finally:
            cap.release()
        if got_any:
            return


def video_frame_at(path, t, max_side=1280):
    """One frame of a video at second t (for thumbnails)."""
    cap = _open_video(path, False, 2)
    if cap is None:
        return None
    try:
        if t and t > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, img = cap.read()
        if not ok or img is None:
            return None
        return fit(img, max_side)
    except Exception:
        return None
    finally:
        cap.release()
