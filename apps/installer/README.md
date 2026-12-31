# Stand-alone installer

One file that installs Python, napari, hierscope and the napari-hierscope plugin, so that users need neither
Python knowledge nor `pip`. Built with conda-forge's [constructor](https://github.com/conda/constructor), the tool
napari uses for its own installers.

| File | Role |
|---|---|
| `construct.yaml` | packages (conda-forge), installer type and texts |
| `post_install.sh` | installs the hierscope and plugin wheels (offline) and creates `~/Applications/hierscope.app` |
| `build_macos.sh` | refreshes the bundled web app, builds the two wheels, runs constructor; with `windows`, cross-builds the Windows installer on a Mac |

    ./build_macos.sh          # -> ~/hierscope-dist/hierscope-<version>-MacOSX-<arch>.pkg
    ./build_macos.sh windows  # -> ~/hierscope-dist/hierscope-<version>-Windows-x86_64.exe (cross-built)

* Installs for the current user only, into `~/Library/hierscope-<version>` (one folder per version, as napari
  does, because the installer cannot install over an existing folder); the app `~/Applications/hierscope.app`
  starts the most recently installed version. Uninstall: delete the app and the `~/Library/hierscope-*` folders.
* Each operating system and processor needs its own build (macOS arm64 / x86_64, Windows `.exe`, Linux `.sh`);
  build them on GitHub Actions for a release.
* Unsigned: on another Mac the first opening needs System Settings ▸ Privacy & Security ▸ Open Anyway (macOS 15 and later; right-click ▸ Open on older versions).
  Signing and notarisation need an Apple Developer ID (`signing_identity_name`, `notarization_identity_name`).
* R is not bundled. The Statistics panel fits mixed models in R when R with lme4/lmerTest (glmmTMB for counts) is
  installed; everything else runs without R.
* Versions and checksums: `VERSIONS.md`. Tested on macOS (Apple silicon) and on a Windows 11 x86-64 laptop.
* The Windows installer can be built on Windows or cross-built on a Mac (see below).

## Windows (`windows/`)

| File | Role |
|---|---|
| `windows/construct.yaml` | same packages as the macOS installer; `.exe` (NSIS), installs into `%LOCALAPPDATA%\hierscope-<version>` without administrator rights |
| `windows/post_install.bat` | installs the two wheels (offline), collects the licence files, creates the shortcuts |
| `windows/shortcuts.ps1` | Start menu and desktop shortcuts (`pythonw.exe launch_hierscope.pyw`, no console); `-Remove` deletes them |
| `windows/launch_hierscope.pyw` | puts the environment's DLL folders on PATH (as `conda activate` would), sets the task-bar icon, logs to `%LOCALAPPDATA%\hierscope\hierscope.log` |
| `windows/pre_uninstall.bat` | removes the shortcuts before the uninstaller deletes the folder |
| `windows/build_windows.ps1` | refreshes the bundled web app, builds the two wheels and the icon, runs constructor |

    powershell -ExecutionPolicy Bypass -File windows\build_windows.ps1 -Python <python with setuptools, wheel, Pillow>
    # -> %USERPROFILE%\hierscope-dist\hierscope-<version>-Windows-x86_64.exe

* User names with a space are allowed (`check_path_spaces: false`); every call uses quoted paths.
* Unsigned: Windows SmartScreen shows "Windows protected your PC" on the first run (More info ▸ Run anyway).
  Signing needs a code-signing certificate (`signing_certificate`).
* The wheel names are listed in `windows/construct.yaml`; the build stops if a version changed without updating them.
* Always test a new build with a PATH that does not contain the installation. MKL loads `libiomp5md.dll` late and Windows
  looks for that file on PATH only; hence `libblas * *openblas` in `windows/construct.yaml`.
* If the window is closed while R is still being looked for (the first seconds), napari asks "Close Window?" and names an
  internal function; *Close* ends the program normally.
* An uninstallation that was interrupted cannot be continued: delete the folder by hand and install again.
* Files placed in `Lib\site-packages` with `extra_files` were missing after the installation: copy such files in
  `post_install.bat` instead.
* When the uninstaller runs directly after the program was used, a folder `tmp\_MEI…` (temporary files of conda, about
  100 MB) can stay behind; it can be deleted.
* napari needs an OpenGL driver. Without one (e.g. a virtual machine without guest tools) hierscope reports that it
  could not start; the interface was tested with a copy of `Library\bin\opengl32sw.dll` (software rendering) placed
  as `opengl32.dll` next to `python.exe`.
* A cross-build must solve for Windows (`CONDA_SUBDIR=win-64`): otherwise macOS/Unix variants of noarch packages
  (pyopengl, ipython, ...) enter the installer. `build_macos.sh windows` stops if it finds one.
* The installer runs `post_install.bat` with a PATH that holds only the installation and `System32`: call other
  programs by their full path (as is done for PowerShell). constructor's default solver (rattler) failed on the
  conda-forge metadata; the build script uses libmamba (`CONDA_SOLVER`).
