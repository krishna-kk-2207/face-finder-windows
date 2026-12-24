"""Windows parts of Face Finder: the disks, the folder window, the desktop icon, opening files and
the app window, and being kind to the laptop (priority, efficiency mode, staying awake, battery).
The Mac versions of the same things are in plat_mac.py; plat.py picks the right one."""
import os
import sys
import logging
import threading
import subprocess
import webbrowser
import ctypes
from ctypes import wintypes

log = logging.getLogger("facefinder")

NAME = "windows"
DATA_BASE = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
SHORTCUTS = True                 # can put an icon on the desktop and in the Start menu
NO_WINDOW = 0x08000000
# folders at the top of a disk that hold Windows and programs, never photos (only skipped in whole-disk scans)
SKIP_AT_ROOT = {"windows", "program files", "program files (x86)", "programdata", "recovery", "perflogs",
                "msocache", "onedrivetemp", "xboxgames", "$getcurrent"}
SKIP_AT_ROOT_OTHER = SKIP_AT_ROOT

def _first(paths):
    for p in paths:
        p = os.path.expandvars(p)
        if os.path.exists(p):
            return p
    return None


VLC = _first([r"%ProgramFiles%\VideoLAN\VLC\vlc.exe", r"%ProgramFiles(x86)%\VideoLAN\VLC\vlc.exe"])
BROWSERS = [r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
            r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
            r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
            r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
            r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"]


# ---------------------------------------------------------------- Windows folder window

class _GUID(ctypes.Structure):
    _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]

    def __init__(self, s):
        import uuid
        u = uuid.UUID(s)
        super().__init__(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))


def _com(ptr, index, restype, *argtypes):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])


def _folder_dialog_modern(title, owner, initial):
    """The normal Windows 'Select folder' window."""
    ole32, shell32 = ctypes.windll.ole32, ctypes.windll.shell32
    dlg = ctypes.c_void_p()
    hr = ole32.CoCreateInstance(ctypes.byref(_GUID("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7")), None, 1,
                                ctypes.byref(_GUID("D57C7288-D4AD-4768-BE02-9D969532D960")), ctypes.byref(dlg))
    if hr != 0 or not dlg:
        raise OSError("no dialog")
    try:
        HR = ctypes.c_long
        opts = wintypes.DWORD()
        _com(dlg, 10, HR, ctypes.POINTER(wintypes.DWORD))(dlg, ctypes.byref(opts))
        _com(dlg, 9, HR, wintypes.DWORD)(dlg, opts.value | 0x20 | 0x40 | 0x800)  # folders, real disk paths
        _com(dlg, 17, HR, wintypes.LPCWSTR)(dlg, title)
        if initial and os.path.isdir(initial):
            item = ctypes.c_void_p()
            shell32.SHCreateItemFromParsingName.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p,
                                                            ctypes.POINTER(ctypes.c_void_p)]
            if shell32.SHCreateItemFromParsingName(initial, None, ctypes.byref(
                    _GUID("43826D1E-E718-42EE-BC55-A1E261C37BFE")), ctypes.byref(item)) == 0 and item:
                _com(dlg, 12, HR, ctypes.c_void_p)(dlg, item)
                _com(item, 2, wintypes.ULONG)(item)
        hr = _com(dlg, 3, HR, wintypes.HWND)(dlg, owner)
        if hr != 0:
            return None  # cancelled
        item = ctypes.c_void_p()
        if _com(dlg, 20, HR, ctypes.POINTER(ctypes.c_void_p))(dlg, ctypes.byref(item)) != 0 or not item:
            return None
        try:
            name = ctypes.c_wchar_p()
            if _com(item, 5, HR, wintypes.DWORD, ctypes.POINTER(ctypes.c_wchar_p))(
                    item, 0x80058000, ctypes.byref(name)) != 0:
                return None
            try:
                return name.value
            finally:
                ole32.CoTaskMemFree(name)
        finally:
            _com(item, 2, wintypes.ULONG)(item)
    finally:
        _com(dlg, 2, wintypes.ULONG)(dlg)


def pick_folder_dialog(title, initial=""):
    out = {}

    def run():
        ole32 = ctypes.windll.ole32
        ole32.CoInitializeEx(None, 0x2)
        try:
            owner = ctypes.windll.user32.GetForegroundWindow()
            out["path"] = _folder_dialog_modern(title, owner, initial)
        except Exception:
            log.exception("folder window failed")
            out["error"] = True
        finally:
            ole32.CoUninitialize()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join()
    return out


# ---------------------------------------------------------------- desktop icon

FOLDER_DESKTOP = "B4BFCC3A-DB2C-424C-B029-7FE99A87C641"
FOLDER_START_MENU = "A77F5D77-2E2B-44C3-A6A2-ABA601054A51"   # Start menu > Programs
LINK_NAME = "Face Finder.lnk"


def _known_folder(guid):
    """A Windows folder such as the Desktop, wherever this user's Windows keeps it (even OneDrive)."""
    p = ctypes.c_wchar_p()
    shell32 = ctypes.windll.shell32
    shell32.SHGetKnownFolderPath.argtypes = [ctypes.POINTER(_GUID), wintypes.DWORD, wintypes.HANDLE,
                                             ctypes.POINTER(ctypes.c_wchar_p)]
    if shell32.SHGetKnownFolderPath(ctypes.byref(_GUID(guid)), 0, None, ctypes.byref(p)) != 0:
        return None
    try:
        return p.value
    finally:
        ctypes.windll.ole32.CoTaskMemFree(p)


def _shell_link(lnk, target, args, workdir, desc):
    """Writes a normal Windows shortcut (.lnk) with the Windows shortcut maker itself."""
    ole32 = ctypes.windll.ole32
    HR = ctypes.c_long
    link = ctypes.c_void_p()
    hr = ole32.CoCreateInstance(ctypes.byref(_GUID("00021401-0000-0000-C000-000000000046")), None, 1,
                                ctypes.byref(_GUID("000214F9-0000-0000-C000-000000000046")), ctypes.byref(link))
    if hr != 0 or not link:
        raise OSError(f"shortcut maker unavailable ({hr & 0xFFFFFFFF:#x})")
    try:
        for idx, val in ((20, target), (11, args), (9, workdir), (7, desc)):   # path, arguments, folder, tooltip
            if _com(link, idx, HR, wintypes.LPCWSTR)(link, val) != 0:
                raise OSError("shortcut details refused")
        _com(link, 17, HR, wintypes.LPCWSTR, ctypes.c_int)(link, target, 0)   # icon = the app's own icon
        pf = ctypes.c_void_p()
        if _com(link, 0, HR, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                link, ctypes.byref(_GUID("0000010B-0000-0000-C000-000000000046")), ctypes.byref(pf)) != 0:
            raise OSError("shortcut cannot be saved")
        try:
            hr = _com(pf, 6, HR, wintypes.LPCWSTR, wintypes.BOOL)(pf, lnk, True)
            if hr != 0:
                raise OSError(f"shortcut not saved ({hr & 0xFFFFFFFF:#x})")
        finally:
            _com(pf, 2, wintypes.ULONG)(pf)
    finally:
        _com(link, 2, wintypes.ULONG)(link)


def _app_target():
    """What a shortcut should start: the app itself, or (when run from source) pythonw + this script."""
    if getattr(sys, "frozen", False):
        return sys.executable, "", os.path.dirname(sys.executable)
    pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    here = os.path.dirname(os.path.abspath(__file__))
    return (pyw if os.path.exists(pyw) else sys.executable), f'"{os.path.abspath(__file__)}"', here


def _link_target(lnk):
    """Which program an existing shortcut starts (None when it can't be read)."""
    ole32 = ctypes.windll.ole32
    HR = ctypes.c_long
    link = ctypes.c_void_p()
    if ole32.CoCreateInstance(ctypes.byref(_GUID("00021401-0000-0000-C000-000000000046")), None, 1,
                              ctypes.byref(_GUID("000214F9-0000-0000-C000-000000000046")), ctypes.byref(link)) != 0 or not link:
        return None
    try:
        pf = ctypes.c_void_p()
        if _com(link, 0, HR, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                link, ctypes.byref(_GUID("0000010B-0000-0000-C000-000000000046")), ctypes.byref(pf)) != 0:
            return None
        try:
            if _com(pf, 5, HR, wintypes.LPCWSTR, wintypes.DWORD)(pf, lnk, 0) != 0:   # Load (read only)
                return None
        finally:
            _com(pf, 2, wintypes.ULONG)(pf)
        buf = ctypes.create_unicode_buffer(2048)
        if _com(link, 3, HR, wintypes.LPWSTR, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)(
                link, buf, len(buf), None, 0) != 0:                                # GetPath
            return None
        return buf.value or None
    finally:
        _com(link, 2, wintypes.ULONG)(link)


def shortcut_on_desktop():
    """True when the desktop already has a Face Finder icon that starts THIS copy of the app
    (an icon left over from a copy that was moved or deleted doesn't count)."""
    d = _known_folder(FOLDER_DESKTOP)
    lnk = os.path.join(d, LINK_NAME) if d else None
    if not lnk or not os.path.exists(lnk):
        return False
    ole32 = ctypes.windll.ole32
    hr = ole32.CoInitializeEx(None, 0x2)
    try:
        target = _link_target(lnk)
    except Exception:
        target = None
    finally:
        if hr in (0, 1):
            ole32.CoUninitialize()
    if not target:
        return True                       # can't tell: don't nag
    same = lambda p: os.path.normcase(os.path.abspath(p))
    return same(target) == same(_app_target()[0])


def make_shortcuts():
    """Puts Face Finder on the desktop and in the Start menu."""
    out = {}

    def run():
        ole32 = ctypes.windll.ole32
        ole32.CoInitializeEx(None, 0x2)
        try:
            target, args, workdir = _app_target()
            made = []
            for guid in (FOLDER_DESKTOP, FOLDER_START_MENU):
                d = _known_folder(guid)
                if d and os.path.isdir(d):
                    _shell_link(os.path.join(d, LINK_NAME), target, args, workdir,
                                "Find a person in your photos and videos")
                    made.append(d)
            out["ok"] = bool(made)
            if not made:
                out["error"] = "Windows did not say where your desktop is."
        except Exception as e:
            log.exception("shortcut failed")
            out["error"] = f"The icon could not be made ({e})."
        finally:
            ole32.CoUninitialize()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(20)
    return out or {"error": "Windows took too long. Please try again."}


# ---------------------------------------------------------------- opening files and the window

NORMAL_PRIORITY = 0x20           # a program opened during a scan must not start with the scan's low priority


def reveal(path):
    """Shows the file selected in its folder."""
    subprocess.Popen(f'explorer /select,"{path}"', creationflags=NORMAL_PRIORITY)


def open_file(path):
    h = _k.GetCurrentProcess()
    was = _k.GetPriorityClass(h)
    _k.SetPriorityClass(h, NORMAL_PRIORITY)
    try:
        os.startfile(path)
    finally:
        _k.SetPriorityClass(h, was)


def play_at(path, seconds):
    """Plays a video in VLC from a moment (only called when VLC is installed)."""
    subprocess.Popen([VLC, f"--start-time={int(seconds)}", path], creationflags=NORMAL_PRIORITY)


def open_window(url):
    exe = _first(BROWSERS)
    if exe:
        subprocess.Popen([exe, f"--app={url}", "--window-size=1360,900"], creationflags=NO_WINDOW)
    else:
        webbrowser.open(url)


def message(text):
    """A small window with a few words, for when the app's own window can't open."""
    ctypes.windll.user32.MessageBoxW(None, text, "Face Finder", 0x40 | 0x10000)   # information sign, in front


def open_privacy_settings():
    return False                 # nothing to allow on Windows


def run_app(serve, quit_app, reopen):
    """Runs the app until it is closed (on Windows the window is the browser's, nothing else to run)."""
    serve()


# ---------------------------------------------------------------- disks

_k32 = ctypes.windll.kernel32
_k32.SetErrorMode(0x0001 | 0x8000)  # never pop "insert a disk" boxes for empty card readers

DRIVE_REMOVABLE, DRIVE_FIXED = 2, 3


def _volume(root):
    name = ctypes.create_unicode_buffer(261)
    fs = ctypes.create_unicode_buffer(261)
    serial, maxlen, flags = wintypes.DWORD(), wintypes.DWORD(), wintypes.DWORD()
    ok = _k32.GetVolumeInformationW(root, name, 261, ctypes.byref(serial), ctypes.byref(maxlen),
                                    ctypes.byref(flags), fs, 261)
    if not ok:
        return None
    free, total = ctypes.c_ulonglong(), ctypes.c_ulonglong()
    _k32.GetDiskFreeSpaceExW(root, None, ctypes.byref(total), ctypes.byref(free))
    return {"label": name.value, "fs": fs.value, "serial": f"{serial.value:08X}",
            "total": total.value, "free": free.value}


def disks():
    """Disks plugged in right now: [{letter, root, label, serial, total, free, kind, cloud, bin}].
    bin = has a Recycle Bin. Pen drives, memory cards and cloud drives have none: Windows deletes from them for good."""
    out = []
    sysdrive = os.environ.get("SystemDrive", "C:").upper()[:1]
    mask = _k32.GetLogicalDrives()
    for i in range(26):
        if not mask & (1 << i):
            continue
        letter = chr(65 + i)
        root = f"{letter}:\\"
        dtype = _k32.GetDriveTypeW(root)
        if dtype not in (DRIVE_REMOVABLE, DRIVE_FIXED):
            continue
        v = _volume(root)
        if not v or not v["total"]:
            continue
        serial = v["serial"] if v["serial"] != "00000000" else f"{v['label']}-{v['total']}"
        cloud = "google drive" in v["label"].lower() or v["fs"].lower() in ("googledrivefs",)
        kind = "laptop" if letter == sysdrive else ("removable" if dtype == DRIVE_REMOVABLE else "disk")
        out.append({"letter": letter, "root": root, "label": v["label"], "serial": serial,
                    "total": v["total"], "free": v["free"], "kind": kind, "cloud": cloud,
                    "bin": dtype == DRIVE_FIXED and not cloud})
    return out


# ---------------------------------------------------------------- being kind to the laptop

_k = ctypes.WinDLL("kernel32", use_last_error=True)
# exact Windows signatures: without them 64-bit handles and flags are passed wrongly and the calls silently fail
_k.GetCurrentProcess.restype = wintypes.HANDLE
_k.GetCurrentProcess.argtypes = []
_k.GetCurrentThread.restype = wintypes.HANDLE
_k.GetCurrentThread.argtypes = []
_k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_k.SetPriorityClass.restype = wintypes.BOOL
_k.GetPriorityClass.argtypes = [wintypes.HANDLE]
_k.GetPriorityClass.restype = wintypes.DWORD
_k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
_k.SetProcessInformation.restype = wintypes.BOOL
_k.SetThreadInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
_k.SetThreadInformation.restype = wintypes.BOOL
_k.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
_k.SetThreadPriority.restype = wintypes.BOOL
_k.SetThreadExecutionState.argtypes = [wintypes.DWORD]
_k.SetThreadExecutionState.restype = wintypes.DWORD
_k.GetSystemPowerStatus.argtypes = [ctypes.c_void_p]
_k.GetSystemPowerStatus.restype = wintypes.BOOL

def keep_awake(on):
    """Stop the laptop going to sleep while a scan runs (must be called from the scan's own thread).
    The screen may still turn off as usual."""
    try:
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        if not _k.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)):
            log.warning("keep-awake request was refused")
    except Exception:
        log.exception("keep-awake failed")


class _PowerThrottling(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


PRIORITY_CLASS = {"gentle": 0x40, "normal": 0x4000, "fast": 0x20}   # idle, below normal, normal


def set_priority(speed):
    """Whole app: gentle = lowest priority, normal = below normal, fast = normal. Gentle also asks
    Windows for efficiency mode (slow, cool, quiet cores) for the whole app."""
    try:
        h = _k.GetCurrentProcess()
        if not _k.SetPriorityClass(h, PRIORITY_CLASS.get(speed, 0x20)):
            log.warning("could not set priority (%s)", ctypes.get_last_error())
        st = _PowerThrottling(1, 0x1, 0x1) if speed == "gentle" else _PowerThrottling(1, 0, 0)   # 0,0 = Windows decides
        _k.SetProcessInformation(h, 4, ctypes.byref(st), ctypes.sizeof(st))   # 4 = ProcessPowerThrottling
    except Exception:
        log.exception("set_priority failed")


def restore_priority():
    set_priority("fast")


def current_priority():
    try:
        return {v: k for k, v in PRIORITY_CLASS.items()}.get(_k.GetPriorityClass(_k.GetCurrentProcess()), "?")
    except Exception:
        return "?"


_in_background = threading.local()


def thread_background(on):
    """A helper thread that opens files: low disk, memory and processor priority plus efficiency mode,
    so the scan never makes the laptop feel slow. Fast speed turns this off."""
    try:
        h = _k.GetCurrentThread()
        was = getattr(_in_background, "on", False)
        if on != was:   # Windows refuses BEGIN twice or END without BEGIN
            _k.SetThreadPriority(h, 0x00010000 if on else 0x00020000)
            _in_background.on = on
        st = _PowerThrottling(1, 0x1, 0x1) if on else _PowerThrottling(1, 0, 0)
        _k.SetThreadInformation(h, 3, ctypes.byref(st), ctypes.sizeof(st))   # 3 = ThreadPowerThrottling
    except Exception:
        log.exception("thread priority failed")


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]


def battery():
    """(on charger, percent) — percent None when there is no battery."""
    try:
        s = _PowerStatus()
        if _k.GetSystemPowerStatus(ctypes.byref(s)):
            pct = None if s.BatteryFlag & 128 or s.BatteryLifePercent > 100 else int(s.BatteryLifePercent)
            return s.ACLineStatus != 0, pct
    except Exception:
        pass
    return True, None


class _SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]


def to_trash(path):
    """Put one file in the Recycle Bin (it can be restored from there). True when it worked.
    Only for disks with a bin (see disks()). If the bin is turned off or too small, Windows asks first."""
    FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 0x4, 0x10, 0x40, 0x400
    FOF_WANTNUKEWARNING = 0x4000
    op = _SHFILEOPSTRUCTW(None, FO_DELETE, os.path.abspath(path) + "\0", None, FOF_SILENT | FOF_NOCONFIRMATION |
                          FOF_ALLOWUNDO | FOF_NOERRORUI | FOF_WANTNUKEWARNING, False, None, None)
    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    return rc == 0 and not op.fAnyOperationsAborted and not os.path.exists(path)
