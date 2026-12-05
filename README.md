# vk-releases

Binaries only: the desktop apps' releases, for the installer to download. There is no source
code here.

Each GitHub release is one folder of files:

- `<app>-<version>`, for example `furniture-0.3.42`: that version's zips, one per platform
  (`<app>-<version>-linux-x64.zip`, `<app>-<version>-windows-x64.zip`). A version's files are
  never replaced once uploaded; a change makes a new version.
- `current`: replaced at each upload. `manifest-linux-x64.txt` and `manifest-windows-x64.txt`
  list each app's latest version with its zip's size and SHA-256, and `installer` and
  `installer.exe` are the installer itself, for a first download.

A release installer reads
`https://github.com/miracla/vk-releases/releases/download/current/manifest-<platform>.txt`,
whose zip lines (`../<app>-<version>/<file>`) point into the apps' own releases.
