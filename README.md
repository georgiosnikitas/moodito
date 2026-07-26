# Moodito

[![Quality Gate Status](https://sonarcloud.io/api/project_badges/measure?project=georgiosnikitas_moodito&metric=alert_status)](https://sonarcloud.io/summary/overall?id=georgiosnikitas_moodito)
[![CI](https://github.com/georgiosnikitas/moodito/actions/workflows/ci.yml/badge.svg)](https://github.com/georgiosnikitas/moodito/actions/workflows/ci.yml)
[![Release](https://github.com/georgiosnikitas/moodito/actions/workflows/release.yml/badge.svg?event=push)](https://github.com/georgiosnikitas/moodito/actions/workflows/release.yml)
[![Python](https://img.shields.io/badge/Python-3.11–3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![macOS](https://img.shields.io/badge/macOS-000000?logo=apple&logoColor=white)](https://www.apple.com/macos/)
[![License](https://img.shields.io/github/license/georgiosnikitas/moodito)](LICENSE)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-ffdd00?style=flat&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/georgiosnikitas)

**Your mood, live in the menu bar.** Moodito is a privacy-first macOS menu bar
companion that turns webcam-visible facial expressions into a live emoji and a
coarse label: happy, sad, surprised, angry, or neutral. When enabled,
multiple-face detection switches to a live count for up to five faces.

Facial-expression detection and history stay on your Mac; camera frames are
never uploaded. The local history powers at-a-glance **charts** and statistics.
Moodito also lets you adjust expression sensitivity and turn multiple-face
detection on or off, alongside break reminders, privacy automations, and
Command-key face gestures.

**Mood Tips are optional.** When you request one, Moodito sends aggregate
statistics for the selected period, plus any activity note you provide, to your
configured AI provider and returns a personalised **wellbeing report**. Facial
expression detection remains entirely on your Mac.

## Features

Everything lives in the menu bar dropdown — small, fast, and out of your way.

- **🙂 Live emotion in the menu bar** — your current mood shown as an emoji +
  label (e.g. `😀 happy`), refreshed several times a second. With multiple-face
  detection enabled, several people in view switch it to the multi-face icon
  and count (e.g. `👥 3 faces`). The top **Detected** row shows the recognised
  emotion and its confidence, or the current face count.
- **📊 Insights submenu** — a rich, at-a-glance dashboard built entirely from
  your own on-device history:
  - **Activity chart** — how much you've been at your Mac, by hour of day.
  - **Emotion heatmap** — a per-emotion grid across the hours of the day, so you
    can spot when you tend to be happy, stressed, or focused.
  - **Statistics table** — time spent and occurrences for every state (neutral,
    happy, surprised, angry, sad, no face, 2+ faces, paused, error) plus totals.
    The multi-face row appears immediately after no-face.
- **🕒 Selectable date range** — by default the insights cover a live, sliding
  **Last 24 Hours** window. With an active license you can turn that off and use
  **Since** / **Range…** to compute the insights over any custom start/end you
  like. Without a license, the range stays pinned to the last 24 hours.
- **✨ AI-powered Mood Tip** — ask your configured AI provider for a detailed,
  personalised wellbeing report based on your selected date range, delivered in
  a scrollable in-app window. **Save as PDF** to export a polished, branded
  report — complete with the Moodito badge, generation date, date range,
  face-scanning time, a full per-emotion breakdown (occurrences, share and
  duration, with totals) and the AI provider/model used.
- **🔌 Bring your own AI provider** — connect **Anthropic**, **Gemini**,
  **OpenAI**, any **OpenAI-compatible** endpoint, or local **Ollama**. Credentials
  are stored locally, and a built-in **Test** button verifies the connection
  before you save.
- **🎚️ Adjustable sensitivity** — fine-tune each expression independently and
  turn multiple-face detection on or off.
- **🔒 Automatic Privacy** — configure microphone mute, speaker mute, dimming
  every connected screen, and screen lock independently for **No Face** and
  **Multiple Faces**. A segmented trigger selector keeps the dialog focused
  while preserving separate hours (`0–23`), minutes (`0–59`), and seconds
  (`0–59`) for all eight trigger/action combinations. Setting all three counters
  to `0` disables that action for that trigger. When the trigger ends, Moodito
  restores each screen's exact brightness, plus the audio levels and speaker
  mute state that were active before Privacy engaged. Turning multiple-face
  detection off prevents the **Multiple Faces** trigger from activating.
- **🙂 Command-key face gestures** — hold **⌘ Command** and blink or tilt your
  head to control macOS. The
  **Gestures…** window appears directly after **Break Timer…** and lets you
  enable each mapping independently: double blink opens Apps, long blink shows
  the Desktop, and head tilts control
  previous/next Space, Mission Control, and App Exposé. Disable
  **Require ⌘ Command key** to use gestures without holding a key. Moodito
  requests Accessibility and Automation for System Events actions. The Command
  modifier is read without monitoring the keyboard event stream. When Command
  is required, system actions run as soon as it is released so the held key does
  not alter their shortcut. Recognition stays in the existing on-device camera
  pipeline; only the resulting shortcut is sent to macOS.
- **⏱️ Break Timer** — set a countdown in hours, minutes, and seconds. An active
  timer shows a clock in the macOS menu bar and its remaining time beside the
  Break Timer option as `[hh:mm:ss]`. When it finishes, Moodito opens a reminder
  to take a break, then starts a fresh countdown after you dismiss it. A
  configurable `0–99%` no-face threshold resets the countdown after a
  sufficiently long time away.
- **🔔 Configurable notifications** — independently control notifications for
  Privacy audio and screen brightness, Break Timer start/finish, data-range and
  export actions, Mood Tips and PDFs, settings changes, pause/resume, each
  detected emotion, multiple-face detection, license changes, and quitting. The
  grouped, scrollable settings window includes Enable All / Disable All controls
  and a live enabled count.
- **🖼️ Customisable display** — toggle **Show Emojis** and **Show Labels**
  independently, or fall back to the clean Moodito icon.
- **⏸️ Pause / Resume** — instantly stop processing and release Moodito's
  webcam handle; Resume reopens it when you are ready.
- **📷 Camera access helper** — a one-click shortcut to grant or re-grant webcam
  permission.
- **💾 Export & erase** — **Download (csv)** your raw detection log, or **Erase**
  all collected data at any time. Your data, your call.
- **🔑 Licensing** — manage your Lemon Squeezy license (buy, activate, deactivate,
  manage) right from the menu.
- **☕ Buy Me a Coffee** — a built-in tip jar with a handy QR code if you'd like
  to support development.

## Requirements

- macOS
- Python 3.11–3.13 (MediaPipe wheels are not yet published for 3.13+)
- A webcam
- Accessibility permission for System Events actions
- Automation permission for Show Desktop, Spaces, Mission Control, and App Exposé

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 app.py
```

On first launch Moodito downloads the MediaPipe `face_landmarker.task` model
(~3.7 MB) next to `app.py`. macOS will prompt for **camera permission** the
first time — grant it, otherwise the app shows a "could not open webcam" error.

The menu bar shows the live emotion (e.g. `😀 happy`), and the dropdown gives you
the full experience described in [Features](#features).

## Build a standalone .app

To produce a double-clickable `Moodito.app` that doesn't need a terminal or an
activated virtualenv:

```bash
./build.sh
```

This uses PyInstaller (see [`moodito.spec`](moodito.spec)) and writes
`dist/Moodito.app`. The bundle is configured as a menu-bar-only app
(`LSUIElement`) and declares `NSCameraUsageDescription`, so on first launch
macOS prompts for camera access for **Moodito** itself.

```bash
open dist/Moodito.app            # run it
cp -R dist/Moodito.app /Applications/   # install it
```

The app is unsigned, so the first launch may require right-click -> **Open** (or
allowing it under System Settings -> Privacy & Security). The model is cached in
`~/Library/Application Support/Moodito/`.

macOS privacy grants apply to the exact signed app copy. If Moodito is installed
in `/Applications`, replace and launch that copy before granting Automation or
Accessibility. A packaged copy launched elsewhere redirects to the installed
app to avoid splitting permissions between two identities. Local ad-hoc rebuilds
still require a fresh grant when the installed app is replaced.

## How it works

1. `FaceWorker` samples webcam frames with OpenCV on a background thread.
2. Each sampled frame is processed on-device by MediaPipe Face Landmarker
  (`detect_for_video`), configured to detect up to five faces.
3. For one face, `emotion.py` combines selected ARKit-style blendshape scores
  into a coarse expression label. With several faces, Moodito reports the
  count when multiple-face detection is on or classifies the first face when
  it is off.
4. A `rumps` timer refreshes the menu bar and records the current state every
  0.3s.
5. Recorded states are persisted locally and aggregated into the **Insights**
  charts and statistics over your selected date range.
6. On request, **Mood Tip** sends aggregate statistics for that range and any
  activity note you provide to your configured AI provider. The returned
  report can be exported as a styled PDF.

Camera frames and raw detection history stay entirely on your Mac. Mood Tip
generation sends only the summary and activity note described above; AI
provider setup separately sends a minimal connection-test prompt. Neither
request includes camera frames.

## Licensing

Moodito integrates with [Lemon Squeezy](https://www.lemonsqueezy.com/) for
license management. A license unlocks **custom date ranges** for the Insights
(without one, the insights stay pinned to the live **Last 24 Hours** window). The
**License** submenu in the menu bar dropdown shows your current **Status**, **Key**,
and **Device** (when licensed) and offers:

- **Activate License…** — prompts for your key and activates it (shown only while
  unlicensed)
- **Deactivate License** — releases this device's activation (shown only while
  licensed)
- **Manage License…** — opens your [Lemon Squeezy orders](https://app.lemonsqueezy.com/my-orders)
  to look up a key you already bought
- **Buy License…** — opens the [storefront](https://georgiosnikitas.lemonsqueezy.com/)

Activation is verified against the Lemon Squeezy
[License API](https://docs.lemonsqueezy.com/api/license-api) and stored in
`~/Library/Application Support/Moodito/license.json`. A licensed copy re-validates
on launch and periodically in the background; if the key has expired or been
deactivated elsewhere, Moodito falls back to the unlicensed experience. Network
errors are treated as transient and never revoke a license. While a license is
active, the Buy Me a Coffee tip jar is hidden.

## Support

If you enjoy Moodito, you can support development by buying me a coffee ☕

[buymeacoffee.com/georgiosnikitas](https://buymeacoffee.com/georgiosnikitas)

<img src="assets/bmc_qr.png" alt="Buy Me a Coffee QR code" width="200">

There's also a **Buy Me a Coffee ☕** item in the menu bar dropdown that opens
the page directly.

## License

Moodito is released under the [MIT License](LICENSE).

