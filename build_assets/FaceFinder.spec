# PyInstaller recipe for the shareable Face Finder folder.
# Build:  .venv\Scripts\pyinstaller.exe --noconfirm --clean build_assets\FaceFinder.spec
import os
import openvino

HERE = os.path.dirname(os.path.abspath(SPEC))           # build_assets
ROOT = os.path.dirname(HERE)                            # FaceFinder
OV_LIBS = os.path.join(os.path.dirname(openvino.__file__), "libs")

# Only the OpenVINO pieces Face Finder uses: the core, the CPU and graphics-chip engines and the
# reader for its own model files. (Leaves out the NPU engine and the readers for other model
# formats: about 120 MB nobody needs.)
OV_KEEP = ["openvino.dll", "openvino_intel_cpu_plugin.dll", "openvino_intel_gpu_plugin.dll",
           "openvino_auto_plugin.dll", "openvino_hetero_plugin.dll", "openvino_ir_frontend.dll",
           "tbb12.dll", "tbbbind_2_5.dll", "tbbmalloc.dll"]
ov_bins = [(os.path.join(OV_LIBS, n), "openvino/libs") for n in OV_KEEP]

datas = [
    (os.path.join(ROOT, "ui.html"), "."),
    (os.path.join(ROOT, "models", "scrfd_10g.xml"), "models"),
    (os.path.join(ROOT, "models", "scrfd_10g.bin"), "models"),
    (os.path.join(ROOT, "models", "w600k_r50.xml"), "models"),
    (os.path.join(ROOT, "models", "w600k_r50.bin"), "models"),
    # "describe the photo" (OpenAI CLIP ViT-B/32, MIT licence; made by build_assets\convert_clip.py)
    (os.path.join(ROOT, "models", "clip_image.xml"), "models"),
    (os.path.join(ROOT, "models", "clip_image.bin"), "models"),
    (os.path.join(ROOT, "models", "clip_text.xml"), "models"),
    (os.path.join(ROOT, "models", "clip_text.bin"), "models"),
    (os.path.join(ROOT, "models", "clip_words.json.gz"), "models"),
    (os.path.join(OV_LIBS, "cache.json"), "openvino/libs"),     # graphics-chip tuning table
]

EXCLUDE = [
    "tkinter", "_tkinter", "unittest", "pydoc", "pydoc_data", "doctest", "lib2to3", "test",
    "setuptools", "pip", "distutils", "IPython", "matplotlib", "pandas", "scipy",
    "onnx", "onnxruntime", "openvino_telemetry", "openvino.tools", "openvino.torch",
    "openvino.frontend.pytorch", "openvino.frontend.tensorflow", "openvino.frontend.jax",
    "openvino.frontend.onnx", "openvino.frontend.paddle", "torch", "tensorflow", "jax",
    "plat_mac",                                               # the Mac parts are not needed on Windows
]

a = Analysis(
    [os.path.join(ROOT, "facefinder.py")],
    pathex=[ROOT],
    binaries=ov_bins,
    datas=datas,
    hiddenimports=["pillow_heif"],
    excludes=EXCLUDE,
    noarchive=False,
    optimize=1,
)


def _drop(dest):
    d = dest.replace("\\", "/").lower()
    name = d.rsplit("/", 1)[-1]
    # every OpenVINO library must live in exactly one place (openvino/libs): it finds its engines
    # next to itself, so a second copy elsewhere could load without them
    if (name.startswith("openvino") or name.startswith("tbb")) and name.endswith(".dll"):
        return not d.startswith("openvino/libs/") or name not in [n.lower() for n in OV_KEEP]
    return False


a.binaries = [b for b in a.binaries if not _drop(b[0])]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Face Finder",
    icon=os.path.join(HERE, "facefinder.ico"),
    version=os.path.join(HERE, "version.txt"),
    console=False,
    disable_windowed_traceback=True,
    upx=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="Face Finder",
)
