"""Start napari with the hierscope panels from the Windows shortcut (run by pythonw.exe of the installation).

The conda environment is not activated by a shortcut, so the folders that hold its DLLs are put on PATH here, as
`conda activate` would do. pythonw.exe has no console: messages and errors go to %LOCALAPPDATA%\\hierscope\\hierscope.log.
"""

import os
import sys

prefix = os.path.dirname(os.path.abspath(sys.executable))
dirs = [prefix] + [os.path.join(prefix, *p) for p in (("Library", "mingw-w64", "bin"), ("Library", "usr", "bin"),
                                                       ("Library", "bin"), ("Scripts",))]
dirs = [d for d in dirs if os.path.isdir(d)]
os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])
os.environ.setdefault("CONDA_PREFIX", prefix)
for d in dirs:
    try:
        os.add_dll_directory(d)
    except OSError:
        pass

log_dir = os.path.join(os.environ.get("LOCALAPPDATA") or prefix, "hierscope")
os.makedirs(log_dir, exist_ok=True)
log = open(os.path.join(log_dir, "hierscope.log"), "w", encoding="utf-8", buffering=1)
if sys.stdout is None:
    sys.stdout = log
if sys.stderr is None:
    sys.stderr = log

try:  # own task-bar entry and icon instead of Python's
    import ctypes

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("CTNLab.hierscope")
except Exception:
    pass

try:
    from napari_hierscope._launch import main

    main(sys.argv[1:])
except Exception:
    import traceback

    traceback.print_exc(file=log)
    try:
        ctypes.windll.user32.MessageBoxW(None, "hierscope could not start. Details are in\n" + log.name,
                                         "hierscope", 0x10)
    except Exception:
        pass
    raise
