# vk-releases

Binaries only: the releases of the vk apps, which the installer downloads. There is no source
code here.

Each GitHub release is one folder of files:

- `<app>`, for example `furniture`: the latest version of that app, one file per platform
  (`<app>-linux-x64.zip`, `<app>-windows-x64.zip`, and an APK for Android). A newer version
  replaces the files.
- `current`: the manifests (`manifest-linux-x64.txt`, `manifest-windows-x64.txt`,
  `manifest-android-arm64.txt`), which list the latest version of each app, and the installer
  itself, for a first download.

To install the apps, download the installer from `current` and run it.
