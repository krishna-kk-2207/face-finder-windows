"""The parts of Face Finder that differ between Windows and Mac. This picks the right file:
plat_win.py on Windows, plat_mac.py on a Mac. Both give the same names, listed in NEEDED.
On GitHub each version has its own repository (face-finder-windows, face-finder-mac) with only its own file."""
import sys

if sys.platform == "darwin":
    from plat_mac import *          # noqa: F401,F403
    import plat_mac as _impl
else:
    from plat_win import *          # noqa: F401,F403
    import plat_win as _impl

NEEDED = ("NAME", "DATA_BASE", "SHORTCUTS", "SKIP_AT_ROOT", "SKIP_AT_ROOT_OTHER", "VLC",
          "pick_folder_dialog", "shortcut_on_desktop", "make_shortcuts", "reveal", "open_file", "play_at",
          "open_window", "open_privacy_settings", "run_app", "disks", "keep_awake", "set_priority",
          "restore_priority", "current_priority", "thread_background", "battery", "to_trash", "message")
_missing = [n for n in NEEDED if not hasattr(_impl, n)]
if _missing:
    raise ImportError(f"{_impl.__name__} is missing {', '.join(_missing)}")
