# Package versions of the installers

Both installers (`construct.yaml` for macOS, `windows/construct.yaml` for Windows) pin the same exact versions from
conda-forge. Change them in both files together, check that each version exists for both platforms, and rebuild both
installers.

```sh
conda search -c conda-forge --override-channels "numpy=2.5.5" --platform win-64
conda search -c conda-forge --override-channels "numpy=2.5.5" --platform osx-arm64
```

## Pinned versions

| Package      | Version     |
|--------------|-------------|
| python       | 3.12.16     |
| napari       | 0.10.0      |
| pyside6      | 6.12.1      |
| numpy        | 2.5.5       |
| scipy        | 1.18.1      |
| pandas       | 3.1.2       |
| scikit-image | 0.26.0      |
| tifffile     | 2026.11.26  |
| pyyaml       | 6.0.3       |

The installers add the wheels `hierscope` and `napari-hierscope`, both 0.1.9. The other conda packages follow from these
versions through conda's solver. The linear-algebra library is OpenBLAS on both platforms, in different builds, so results
can differ in the last digits (about 1e-15). For the complete list of one installation:
`conda list --explicit -p <installed folder>`.

## Installers of version 0.1.9 (31 December 2026)

| Installer | Size | SHA-256 |
|---|---|---|
| `hierscope-0.1.9-MacOSX-arm64.pkg` | 383 MB | `7563601e57743f3c62fd881e6836f5ae0a6216aa2bc2b80abec9a0af42f544d1` |
| `hierscope-0.1.9-Windows-x86_64.exe` | 425 MB | `1b26493b54bd4df2e6b95c4a770e8350e01a52f17bf0f3939e2cc890a7b7fdaa` |
