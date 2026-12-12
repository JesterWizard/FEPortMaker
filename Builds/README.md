# FEPortMaker builds

Download the ZIP for the version you want, extract it, and run **Run FE Portrait Maker.bat**. These are Windows source packages. Install Python 3.10 or newer with Tk first. The launcher downloads the Python dependencies on first use.

| Version | Changes |
| --- | --- |
| [v0.95.4](FEPortMaker%20v0.95.4.zip) | Sprite Cleaner keeps the selected role active and adds regions with each click. Auto-advance is now optional. |
| [v0.95.3](FEPortMaker%20v0.95.3.zip) | Portrait Maker checks the 16-colour limit only on the GBA Portrait. Full-body references can use any palette. |
| [v0.95.2](FEPortMaker%20v0.95.2.zip) | Resizable help for all three tabs, keyboard shortcuts and a smaller installation without OpenCV. Includes the v0.95.1 half-blink fixes. |

## Publish another build

1. Update the version in `APP_TITLE` in `fe_app.py`. Update the download link in the main README and add a row above.
2. Run `python tools/run_tests.py` from the repository root with the project environment active.
3. Run `python tools/build_release.py`. The script reads the version from the app and packages only the listed runtime files. It refuses to overwrite an existing build.
4. Extract the new ZIP to a separate folder and check startup, Help, Preview and PNG export. Commit the tested ZIP with its documentation.

Keep previous versions available for users who need to roll back. Never package the entire working directory. Local history can contain prompts and file paths.
