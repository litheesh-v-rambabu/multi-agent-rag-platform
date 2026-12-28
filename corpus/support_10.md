---
category: technical
---
# App crashing on startup

If the desktop app closes immediately after it opens, first update to the latest version from the download page. Version 4.2.0 fixed a crash on startup caused by a corrupted local cache.

To clear the cache manually, quit the app and delete the `Cache` folder in the app data directory (`%APPDATA%` on Windows, `~/Library/Application Support` on macOS). Your data is stored on the server and is not lost.

If the crash continues, start the app with the `--disable-gpu` flag to rule out graphics driver problems, then send the crash log from the `logs` folder to support in a technical ticket.
