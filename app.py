"""Moodito — a macOS menu bar app that recognises your emotions.

It captures frames from the webcam, runs Google's MediaPipe Face
Landmarker to extract facial blendshapes, maps them to a coarse emotion,
and shows it as an emoji + label in the menu bar title.
"""

from __future__ import annotations

import ctypes
import csv
import json
import math
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta

import certifi
import cv2
import mediapipe as mp
import rumps
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from emotion import (
    DEFAULT_SENSITIVITY,
    EMOTION_EMOJI,
    MULTI_FACE_LABEL,
    SENSITIVITY_EMOTIONS,
    SENSITIVITY_LEVELS,
    EmotionResult,
    infer_emotion,
)
from gestures import (
    DEFAULT_GESTURES,
    DEFAULT_REQUIRE_COMMAND,
    GESTURE_KEYS,
    GESTURE_SPECS,
    SYSTEM_EVENT_GESTURES,
    GestureDetector,
    command_key_down,
    perform_gesture_action,
    pose_angles_from_matrix,
    request_accessibility_access,
)

MODEL_FILENAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
HTTPS_CONTEXT = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
HTTPS_CONTEXT.minimum_version = ssl.TLSVersion.TLSv1_2
HTTPS_CONTEXT.load_default_certs()
HTTPS_CONTEXT.load_verify_locations(cafile=certifi.where())
# Colored app icon shown in the menu bar when "icon only" mode is enabled.
MENUBAR_ICON = "assets/moodito.png"
# Support / tip jar link opened from the menu.
BMC_URL = "https://buymeacoffee.com/georgiosnikitas"
# QR code image (bundled) shown under the Buy Me a Coffee menu item.
BMC_QR = "assets/bmc_qr.png"
# Lemon Squeezy storefront where a license can be purchased.
LICENSE_BUY_URL = "https://georgiosnikitas.lemonsqueezy.com/"
# Lemon Squeezy customer portal used to look up past orders / license keys.
LICENSE_RESTORE_URL = "https://app.lemonsqueezy.com/my-orders"
# Lemon Squeezy License API base (separate from the main API; no auth needed).
LICENSE_API_BASE = "https://api.lemonsqueezy.com/v1/licenses"
# Network timeout (seconds) for license API calls.
LICENSE_API_TIMEOUT = 10
# Title shown on every license-related alert dialog.
LICENSE_ALERT_TITLE = "Moodito License"
# How often (seconds) an active license is re-validated in the background.
LICENSE_RECHECK_INTERVAL = 6 * 60 * 60
# Outcomes returned by validate_license().
LICENSE_VALID = "valid"  # confirmed active by Lemon Squeezy
LICENSE_INVALID = "invalid"  # reachable, but expired/disabled/deactivated
LICENSE_UNREACHABLE = "unreachable"  # network/server error (treated as transient)
# Store the model in a writable per-user directory so it works both when run
# from source and when packaged as a read-only .app bundle.
DATA_DIR = os.path.expanduser("~/Library/Application Support/Moodito")
INSTALLED_APP_PATH = "/Applications/Moodito.app"
APP_BUNDLE_IDENTIFIER = "com.moodito.app"
MODEL_PATH = os.path.join(DATA_DIR, MODEL_FILENAME)
# Persisted user preferences (e.g. the "icon only" display mode).
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")
# Persisted license activation (key + Lemon Squeezy instance id).
LICENSE_PATH = os.path.join(DATA_DIR, "license.json")
# Persisted usage statistics (time + occurrences per emotion).
STATS_PATH = os.path.join(DATA_DIR, "stats.json")
# Raw per-sample detection log (one row per refresh tick).
RAW_PATH = os.path.join(DATA_DIR, "raw_data.csv")
# Column labels for the raw detection log.
RAW_HEADER = ["timestamp", "state", "score"]
# Emotions accumulated in the statistics.
NO_FACE_LABEL = "no face"
TRACKED_EMOTIONS = [
    "neutral",
    "happy",
    "surprised",
    "angry",
    "sad",
    NO_FACE_LABEL,
    MULTI_FACE_LABEL,
]
# Non-emotion states that are also tracked.
EXTRA_STATES = ["paused", "error"]
# All statistic rows, in display order.
STAT_KEYS = TRACKED_EMOTIONS + EXTRA_STATES
# The genuine facial emotions (excludes face-count/paused/error states). Used to
# count how many emotions a generated report is actually based on.
REPORT_EMOTIONS = ("happy", "sad", "surprised", "angry", "neutral")
# Emoji shown for each statistic row (emotions reuse EMOTION_EMOJI).
STAT_EMOJI = {**EMOTION_EMOJI, "paused": "⏸️", "error": "⚠️"}
# Title shown on the statistics datetime-range prompt and its error alerts.
STATS_RANGE_TITLE = "Datetime Range"
# Title shown on the irreversible "Erase" confirmation dialog.
STATS_ERASE_TITLE = "Erase All Data"

# AI providers offered in the "AI Provider" dialog, in display order.
AI_PROVIDERS = ("Anthropic", "Gemini", "OpenAI", "OpenAI Compatible", "Ollama")
# Provider selected by default until the user picks one.
DEFAULT_AI_PROVIDER = "Anthropic"
# Credential fields each provider requires, in the order they are shown.
AI_PROVIDER_FIELDS = {
    "Anthropic": ("api_key", "model"),
    "Gemini": ("api_key", "model"),
    "OpenAI": ("api_key", "model"),
    "OpenAI Compatible": ("url", "api_key", "model"),
    "Ollama": ("url", "model"),
}
# Human-readable label for each credential field key.
AI_FIELD_LABELS = {"url": "URL", "api_key": "API Key", "model": "Model"}
# Placeholder text shown in each empty credential field.
AI_FIELD_PLACEHOLDERS = {
    "url": "https://…",
    "api_key": "Your API key",
    "model": "Model name",
}
# Network timeout (seconds) for LLM API calls.
LLM_API_TIMEOUT = 120
# Upper bound on tokens requested from the LLM (room for a detailed report).
LLM_MAX_TOKENS = 2500
# Anthropic Messages API endpoint + required version header.
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
# OpenAI chat-completions endpoint (also the shape used by compatible servers).
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
# Google Gemini generateContent base (model + API key are appended per request).
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
# Title shown on every Mood Tip alert dialog.
MOOD_TIP_TITLE = "Moodito Mood Tip"
# Placeholder shown in the Mood Tip window before a report is generated.
MOOD_TIP_INTRO = (
    "Click “Generate Report” to create a wellbeing report from your "
    "selected date range.\n\nThe report is written by your configured AI "
    "provider, so it can take a few moments to arrive."
)
# Message shown while the LLM is being contacted.
MOOD_TIP_WAIT = "Please wait… contacting your AI provider. This can take a moment."
# Prefix of the message shown when a report could not be generated. Used to
# tell a real report apart from an error when deciding whether to allow saving.
MOOD_TIP_ERROR_PREFIX = "Could not get a mood report:"
# Default file name suggested when saving a generated report as a PDF.
MOOD_TIP_PDF_NAME = "Moodito Mood Report.pdf"
# Brand accent colour (RGB 0-1) used for the PDF report's header and headings.
PDF_ACCENT_RGB = (0.45, 0.36, 0.86)
# About-window content shown from the clickable version footer.
APP_AUTHOR = "Georgios Nikitas"
ABOUT_DESCRIPTION = (
    "Your mood, live in the menu bar. Moodito is a privacy-first macOS menu bar "
    "companion that turns webcam-visible facial expressions into a live emoji "
    "and a coarse label: happy, sad, surprised, angry, or neutral. When enabled, "
    "multiple-face detection switches to a live count for up to five faces.\n\n"
    "Facial-expression detection and history stay on your Mac; camera frames "
    "are never uploaded. The local history powers at-a-glance charts and "
    "statistics. Moodito also lets you adjust expression sensitivity and turn "
    "multiple-face detection on or off, alongside break reminders, privacy "
    "automations, and Command-key face gestures.\n\n"
    "Mood Tips are optional. When you request one, Moodito sends aggregate "
    "statistics for the selected period, plus any activity note you provide, "
    "to your configured AI provider and returns a personalised wellbeing "
    "report. Facial expression detection remains entirely on your Mac."
)
ABOUT_BOLD_PHRASES = (
    "Your mood, live in the menu bar.",
    "charts",
    "Mood Tips are optional.",
    "wellbeing report",
)

# How often (seconds) the menu bar title is refreshed from the latest result.
UI_REFRESH_INTERVAL = 0.3
# Target webcam sampling rate (seconds between processed frames).
SAMPLE_INTERVAL = 0.15
GESTURE_FACE_LOSS_GRACE_SECONDS = 1.0
# Maximum faces MediaPipe detects in one camera frame.
MAX_DETECTED_FACES = 5
# Binary sensitivity control for whether multiple faces replace emotion inference.
MULTI_FACE_SENSITIVITY = "multi_face"
MULTI_FACE_SENSITIVITY_LEVELS = ("off", "on")
DEFAULT_MULTI_FACE_SENSITIVITY = "on"
SENSITIVITY_TARGETS = (*SENSITIVITY_EMOTIONS, MULTI_FACE_SENSITIVITY)


def _sensitivity_levels(target: str) -> tuple[str, ...]:
    if target == MULTI_FACE_SENSITIVITY:
        return MULTI_FACE_SENSITIVITY_LEVELS
    if target in SENSITIVITY_EMOTIONS:
        return SENSITIVITY_LEVELS
    return ()


def _default_sensitivity(target: str) -> str:
    if target == MULTI_FACE_SENSITIVITY:
        return DEFAULT_MULTI_FACE_SENSITIVITY
    return DEFAULT_SENSITIVITY


def _sensitivity_title(target: str) -> str:
    if target == MULTI_FACE_SENSITIVITY:
        return "Multiple Faces"
    return target.capitalize()


# Privacy is opt-in so upgrading Moodito never changes the system unexpectedly.
PRIVACY_CHANNELS = ("microphone", "speakers")
PRIVACY_ACTIONS = (*PRIVACY_CHANNELS, "screen_brightness", "lock_screen")
PRIVACY_TRIGGERS = ("no_face", "multi_face")
PRIVACY_TRIGGER_LABELS = {
    "no_face": "No Face",
    "multi_face": "Multiple Faces",
}
MAX_PRIVACY_HOURS = 23
MAX_PRIVACY_MINUTES = 59
MAX_PRIVACY_COMPONENT_SECONDS = 59
MAX_PRIVACY_SECONDS = (
    MAX_PRIVACY_HOURS * 3600
    + MAX_PRIVACY_MINUTES * 60
    + MAX_PRIVACY_COMPONENT_SECONDS
)
DEFAULT_PRIVACY_MICROPHONE_SECONDS = 0
DEFAULT_PRIVACY_SPEAKERS_SECONDS = 0
DEFAULT_PRIVACY_SCREEN_BRIGHTNESS_SECONDS = 0
DEFAULT_PRIVACY_LOCK_SCREEN_SECONDS = 0
DEFAULT_BREAK_TIMER_SECONDS = 0
DEFAULT_BREAK_TIMER_RESET_PERCENT = 0
MAX_BREAK_TIMER_RESET_PERCENT = 99
BREAK_TIMER_STATUS_SYMBOL = "⏱"
BREAK_TIMER_LABEL = "Break Timer"
BREAK_TIMER_MENU_TITLE = f"{BREAK_TIMER_LABEL}…"
PAUSE_SYMBOL = "pause.fill"
PRIVACY_NOTIFICATION_TITLE = "Moodito Privacy"
BREAK_TIMER_NOTIFICATION_TITLE = "Moodito Break Timer"
NO_FACE_NOTIFICATION_MESSAGE = "No face was detected."
FACE_VISIBLE_NOTIFICATION_MESSAGE = "Your face is visible again."
MULTI_FACE_NOTIFICATION_MESSAGE = "Multiple faces were detected."
MULTI_FACE_ENDED_NOTIFICATION_MESSAGE = "Multiple faces are no longer detected."
# Notification events grouped in the order shown in the settings dialog.
NOTIFICATION_GROUPS = (
    (
        "Privacy",
        (
            ("microphone_muted", "Microphone muted", "mic.slash.fill"),
            ("microphone_unmuted", "Microphone unmuted", "mic.fill"),
            ("speakers_off", "Speakers volume off", "speaker.slash.fill"),
            ("speakers_on", "Speakers volume on", "speaker.wave.2.fill"),
            ("brightness_dimmed", "Brightness dimmed", "sun.min.fill"),
            ("brightness_restored", "Brightness restored", "sun.max.fill"),
        ),
    ),
    (
        BREAK_TIMER_LABEL,
        (
            ("break_timer_started", "Break Timer started", "clock"),
            ("break_timer_finished", "Break Timer finished", "bell.fill"),
        ),
    ),
    (
        "Mood & Data",
        (
            ("data_range_changed", "Data range changed", "calendar"),
            ("mood_tip_generated", "Mood Tip generated", "text.bubble"),
            ("mood_tip_pdf_exported", "Mood Tip exported to PDF", "doc.text"),
            ("csv_downloaded", "CSV downloaded", "square.and.arrow.down"),
            ("data_erased", "Data erased", "trash"),
        ),
    ),
    (
        "Settings & Activity",
        (
            ("privacy_settings_changed", "Privacy settings changed", "lock.shield"),
            ("sensitivity_changed", "Sensitivity changed", "slider.horizontal.3"),
            ("ai_provider_changed", "AI provider changed", "sparkles"),
            ("app_paused", "Moodito paused", PAUSE_SYMBOL),
            ("app_resumed", "Moodito resumed", "play.fill"),
        ),
    ),
    (
        "Detected Emotion",
        (
            ("emotion_neutral", "Neutral detected", "minus.circle"),
            ("emotion_happy", "Happy detected", "face.smiling"),
            ("emotion_surprised", "Surprised detected", "exclamationmark.circle"),
            ("emotion_angry", "Angry detected", "bolt.fill"),
            ("emotion_sad", "Sad detected", "cloud.rain"),
            ("emotion_no_face", "No face detected", "eye.slash"),
            (
                "emotion_multiple_faces",
                "Multiple faces detected",
                "person.2.fill",
            ),
        ),
    ),
    (
        "License & App",
        (
            ("license_activated", "License activated", "checkmark.seal"),
            ("license_deactivated", "License deactivated", "xmark.seal"),
            ("app_quit", "Moodito quit", "power"),
        ),
    ),
)
NOTIFICATION_OPTIONS = tuple(
    option for _group, options in NOTIFICATION_GROUPS for option in options
)
NOTIFICATION_KEYS = tuple(option[0] for option in NOTIFICATION_OPTIONS)
DEFAULT_NOTIFICATIONS = {
    key: not key.startswith("emotion_") for key in NOTIFICATION_KEYS
}
NOTIFICATION_MESSAGES = {
    "microphone_muted": (PRIVACY_NOTIFICATION_TITLE, "Microphone muted", NO_FACE_NOTIFICATION_MESSAGE),
    "microphone_unmuted": (PRIVACY_NOTIFICATION_TITLE, "Microphone unmuted", FACE_VISIBLE_NOTIFICATION_MESSAGE),
    "speakers_off": (PRIVACY_NOTIFICATION_TITLE, "Speakers volume off", NO_FACE_NOTIFICATION_MESSAGE),
    "speakers_on": (PRIVACY_NOTIFICATION_TITLE, "Speakers volume on", FACE_VISIBLE_NOTIFICATION_MESSAGE),
    "brightness_dimmed": (PRIVACY_NOTIFICATION_TITLE, "Brightness dimmed", NO_FACE_NOTIFICATION_MESSAGE),
    "brightness_restored": (PRIVACY_NOTIFICATION_TITLE, "Brightness restored", FACE_VISIBLE_NOTIFICATION_MESSAGE),
    "break_timer_started": (BREAK_TIMER_NOTIFICATION_TITLE, "Break Timer started", "Your break countdown is running."),
    "break_timer_finished": (BREAK_TIMER_NOTIFICATION_TITLE, "Break Timer finished", "It is time to take a break."),
    "data_range_changed": ("Moodito", "Data range changed", "Insights now use the selected date range."),
    "mood_tip_generated": ("Moodito", "Mood Tip ready", "Your Mood Tip was generated successfully."),
    "mood_tip_pdf_exported": ("Moodito", "Mood Tip PDF saved", "Your Mood Tip was exported successfully."),
    "csv_downloaded": ("Moodito", "CSV downloaded", "Your selected data was exported successfully."),
    "data_erased": ("Moodito", "Data erased", "Recorded statistics and detection history were erased."),
    "privacy_settings_changed": ("Moodito", "Privacy settings updated", "Privacy actions were changed."),
    "sensitivity_changed": ("Moodito", "Sensitivity updated", "Emotion sensitivity settings were changed."),
    "ai_provider_changed": ("Moodito", "AI provider updated", "AI provider settings were changed."),
    "app_paused": ("Moodito", "Moodito paused", "Face detection is paused."),
    "app_resumed": ("Moodito", "Moodito resumed", "Face detection has resumed."),
    "emotion_neutral": ("Moodito", "Neutral detected", "Moodito now detects a neutral expression."),
    "emotion_happy": ("Moodito", "Happy detected", "Moodito now detects a happy expression."),
    "emotion_surprised": ("Moodito", "Surprised detected", "Moodito now detects a surprised expression."),
    "emotion_angry": ("Moodito", "Angry detected", "Moodito now detects an angry expression."),
    "emotion_sad": ("Moodito", "Sad detected", "Moodito now detects a sad expression."),
    "emotion_no_face": ("Moodito", "No face detected", "No face is currently visible."),
    "emotion_multiple_faces": ("Moodito", "Multiple faces detected", "Multiple faces are currently visible."),
    "license_activated": ("Moodito", "License activated", "Your Moodito license is active."),
    "license_deactivated": ("Moodito", "License deactivated", "Your Moodito license is no longer active."),
    "app_quit": ("Moodito", "Moodito quit", "Tracking has stopped."),
}
EMOTION_NOTIFICATION_EVENTS = {
    "neutral": "emotion_neutral",
    "happy": "emotion_happy",
    "surprised": "emotion_surprised",
    "angry": "emotion_angry",
    "sad": "emotion_sad",
    NO_FACE_LABEL: "emotion_no_face",
    MULTI_FACE_LABEL: "emotion_multiple_faces",
}


@dataclass(frozen=True)
class AudioState:
    """Audio values captured before Privacy mutes the selected channels."""

    input_volume: int | None = None
    output_volume: int | None = None
    output_muted: bool | None = None


@dataclass(frozen=True)
class PrivacyMuteResult:
    """Audio state to restore and whether the requested mute fully succeeded."""

    state: AudioState
    applied: bool


@dataclass(frozen=True)
class ScreenBrightnessState:
    """Display brightness captured before Privacy dims the screen."""

    display_id: int
    level: float


def resource_path(name: str) -> str:
    """Resolve a bundled resource path for both source and PyInstaller runs."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


def app_version() -> str:
    """Return the app version without hard-coding it.

    In the packaged app the version comes from the bundle's Info.plist
    (``CFBundleShortVersionString``, set from the release tag at build time).
    Running from source it falls back to the ``MOODITO_VERSION`` environment
    variable, then to ``"dev"``.
    """
    if getattr(sys, "frozen", False):
        try:
            from Foundation import NSBundle

            version = NSBundle.mainBundle().objectForInfoDictionaryKey_(
                "CFBundleShortVersionString"
            )
            if version:
                return str(version)
        except Exception:  # noqa: BLE001 - not running inside a bundle
            pass
    return os.environ.get("MOODITO_VERSION", "dev")


def ensure_model() -> None:
    """Download the MediaPipe Face Landmarker model if it is not present."""
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    download_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=DATA_DIR,
            prefix=f".{MODEL_FILENAME}.",
            suffix=".download",
            delete=False,
        ) as download:
            download_path = download.name
        with urllib.request.urlopen(MODEL_URL, context=HTTPS_CONTEXT) as response:
            with open(download_path, "wb") as model_file:
                shutil.copyfileobj(response, model_file)
        os.replace(download_path, MODEL_PATH)
    except Exception:
        if download_path is not None:
            try:
                os.remove(download_path)
            except OSError:
                pass
        raise


def load_settings() -> dict:
    """Load persisted preferences, returning an empty dict if none exist."""
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(settings: dict) -> None:
    """Persist preferences to disk (best-effort)."""
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
            json.dump(settings, fh)
    except OSError:
        pass


def load_license() -> dict:
    """Load the stored license activation, or an empty dict if none exists."""
    try:
        with open(LICENSE_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_license(license_data: dict) -> None:
    """Persist the license activation to disk (best-effort)."""
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(LICENSE_PATH, "w", encoding="utf-8") as fh:
            json.dump(license_data, fh)
    except OSError:
        pass


def clear_license() -> None:
    """Remove the stored license activation (best-effort)."""
    try:
        os.remove(LICENSE_PATH)
    except OSError:
        pass


def is_license_active(license_data: dict) -> bool:
    """True if the stored license has both a key and an activation instance."""
    return bool(license_data.get("license_key") and license_data.get("instance_id"))


def mask_license_key(key: str) -> str:
    """Mask a license key for display, revealing only the last 4 characters."""
    key = (key or "").strip()
    if not key:
        return "—"
    tail = key[-4:]
    return f"•••• {tail}"


def license_instance_name() -> str:
    """A human label sent to Lemon Squeezy to identify this activation."""
    try:
        host = socket.gethostname() or "Mac"
    except OSError:
        host = "Mac"
    return f"Moodito on {host}"


def _license_api_request(action: str, params: dict) -> dict:
    """POST to the Lemon Squeezy License API and return the parsed JSON body.

    Returns the decoded response for both success (2xx) and documented client
    errors (4xx), which also carry a JSON body with an ``error`` field.
    """
    url = f"{LICENSE_API_BASE}/{action}"
    body = urllib.parse.urlencode(params).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    try:
        with urllib.request.urlopen(
            request, timeout=LICENSE_API_TIMEOUT, context=HTTPS_CONTEXT
        ) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 429 or 500 <= exc.code < 600:
            raise
        try:
            return json.load(exc)
        except ValueError:
            return {"error": f"HTTP {exc.code}"}


def activate_license(key: str, instance_name: str) -> tuple[bool, str, str]:
    """Activate a license key with Lemon Squeezy.

    Returns (ok, message, instance_id). On success ``instance_id`` is the
    non-empty Lemon Squeezy activation instance id.
    """
    try:
        data = _license_api_request(
            "activate", {"license_key": key, "instance_name": instance_name}
        )
    except (OSError, ValueError) as exc:
        return False, f"could not reach license server: {exc}", ""
    if not data.get("activated"):
        return False, str(data.get("error") or "activation failed"), ""
    instance = data.get("instance") if isinstance(data.get("instance"), dict) else {}
    instance_id = str(instance.get("id") or "")
    if not instance_id:
        return False, "activation succeeded but no instance id was returned", ""
    return True, "activated", instance_id


def validate_license(key: str, instance_id: str) -> str:
    """Validate a previously activated license key instance.

    Returns one of ``LICENSE_VALID`` (still active), ``LICENSE_INVALID``
    (reachable but expired/disabled/deactivated) or ``LICENSE_UNREACHABLE``
    (network/server error — caller should treat as transient).
    """
    try:
        data = _license_api_request(
            "validate", {"license_key": key, "instance_id": instance_id}
        )
    except (OSError, ValueError):
        return LICENSE_UNREACHABLE
    return LICENSE_VALID if data.get("valid") else LICENSE_INVALID


def deactivate_license(key: str, instance_id: str) -> tuple[bool, str]:
    """Deactivate a license key instance with Lemon Squeezy.

    Returns (ok, message).
    """
    try:
        data = _license_api_request(
            "deactivate", {"license_key": key, "instance_id": instance_id}
        )
    except (OSError, ValueError) as exc:
        return False, f"could not reach license server: {exc}"
    if data.get("deactivated"):
        return True, "deactivated"
    return False, str(data.get("error") or "deactivation failed")


def ai_provider_config_error(provider: str, config: dict) -> str:
    """Return a human-readable reason if ``config`` is incomplete, else ``""``.

    Validates that the provider is known and that every credential field it
    requires (per ``AI_PROVIDER_FIELDS``) is filled in.
    """
    if provider not in AI_PROVIDERS:
        return "unknown AI provider"
    fields = AI_PROVIDER_FIELDS[provider]
    if "api_key" in fields and not str(config.get("api_key", "")).strip():
        return "no API key configured"
    if "url" in fields and not str(config.get("url", "")).strip():
        return "no URL configured"
    if "model" in fields and not str(config.get("model", "")).strip():
        return "no model configured"
    return ""


def _llm_error_detail(data: dict) -> str:
    """Pull a human-readable message out of an error response body."""
    if not isinstance(data, dict):
        return ""
    err = data.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or "")
    if isinstance(err, str):
        return err
    return ""


def _llm_post_json(url: str, payload: dict, headers: dict | None = None) -> dict:
    """POST ``payload`` as JSON and return the parsed JSON response.

    Raises ``ValueError`` on an HTTP error response (with the provider's error
    message when available); network failures surface as ``OSError``.
    """
    body = json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(
        url, data=body, method="POST", headers=request_headers
    )
    try:
        with urllib.request.urlopen(
            request, timeout=LLM_API_TIMEOUT, context=HTTPS_CONTEXT
        ) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            detail = _llm_error_detail(json.load(exc))
        except ValueError:
            detail = ""
        raise ValueError(detail or f"HTTP error {exc.code}") from exc


def _llm_text(data: dict, getter) -> str:
    """Extract the reply text from ``data`` via ``getter``, validating it."""
    try:
        text = getter(data)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("unexpected response from provider") from exc
    text = str(text).strip()
    if not text:
        raise ValueError("provider returned an empty response")
    return text


def _openai_chat_url(base: str) -> str:
    """Return the chat-completions endpoint for an OpenAI-compatible base URL."""
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _ollama_chat_url(base: str) -> str:
    """Return the /api/chat endpoint for an Ollama server base URL."""
    base = base.rstrip("/")
    if base.endswith("/api/chat"):
        return base
    return f"{base}/api/chat"


def call_llm(provider: str, config: dict, prompt: str) -> str:
    """Send ``prompt`` to the configured provider and return its text reply.

    ``config`` is the per-provider field dict (url/api_key/model). Raises
    ``ValueError`` on misconfiguration or an error/unknown response, and
    ``OSError`` on a network failure.
    """
    error = ai_provider_config_error(provider, config)
    if error:
        raise ValueError(error)
    api_key = str(config.get("api_key", "")).strip()
    model = str(config.get("model", "")).strip()
    url = str(config.get("url", "")).strip()

    if provider == "Anthropic":
        data = _llm_post_json(
            ANTHROPIC_API_URL,
            {
                "model": model,
                "max_tokens": LLM_MAX_TOKENS,
                "messages": [{"role": "user", "content": prompt}],
            },
            {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION},
        )
        return _llm_text(data, lambda d: d["content"][0]["text"])

    if provider == "Gemini":
        endpoint = (
            f"{GEMINI_API_BASE}/{urllib.parse.quote(model)}:generateContent"
            f"?key={urllib.parse.quote(api_key)}"
        )
        data = _llm_post_json(endpoint, {"contents": [{"parts": [{"text": prompt}]}]})
        return _llm_text(
            data, lambda d: d["candidates"][0]["content"]["parts"][0]["text"]
        )

    if provider == "Ollama":
        data = _llm_post_json(
            _ollama_chat_url(url),
            {
                "model": model,
                "stream": False,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        return _llm_text(data, lambda d: d["message"]["content"])

    # OpenAI and OpenAI Compatible share the chat-completions API. Newer OpenAI
    # models reject "max_tokens" and require "max_completion_tokens"; fall back
    # to that automatically when the server reports it.
    endpoint = OPENAI_API_URL if provider == "OpenAI" else _openai_chat_url(url)
    headers = {"Authorization": f"Bearer {api_key}"}

    def _openai_request(token_param: str) -> dict:
        return _llm_post_json(
            endpoint,
            {
                "model": model,
                token_param: LLM_MAX_TOKENS,
                "messages": [{"role": "user", "content": prompt}],
            },
            headers,
        )

    try:
        data = _openai_request("max_tokens")
    except ValueError as exc:
        if "max_completion_tokens" not in str(exc):
            raise
        data = _openai_request("max_completion_tokens")
    return _llm_text(data, lambda d: d["choices"][0]["message"]["content"])


def test_ai_connection(provider: str, config: dict) -> tuple[bool, str]:
    """Verify the provider config by making a tiny live request.

    Returns ``(ok, message)``: on success ``ok`` is True with a friendly note;
    on failure ``ok`` is False with the reason (config or network/API error).
    """
    error = ai_provider_config_error(provider, config)
    if error:
        return False, error
    try:
        call_llm(provider, config, "Reply with the single word: OK")
    except (OSError, ValueError) as exc:
        return False, str(exc)
    return True, "Connection successful."


def _format_hourly_durations(values: list[float]) -> str:
    """Summarise 24 hourly seconds-buckets as compact 'HH:duration' pairs.

    Only non-empty hours are listed; an all-empty day renders as 'none'.
    """
    parts = [
        f"{hour:02d}h {format_duration(seconds)}"
        for hour, seconds in enumerate(values)
        if seconds > 0
    ]
    return ", ".join(parts) if parts else "none"


def build_mood_report_prompt(
    start: datetime,
    end: datetime | None,
    stats: dict,
    hourly_activity: list[float],
    hourly_emotion: dict,
    activity: str = "",
) -> str:
    """Build the prompt asking the LLM for a detailed mood report.

    Uses the full aggregated detail of the data collected within the selected
    date range: per-state durations/shares/occurrences plus the hourly activity
    and per-emotion hourly breakdown. If ``activity`` is provided, it is
    included as context about what the user was doing during the period.
    """
    end_text = "now" if end is None else format_datetime(end)
    total = sum(entry.get("seconds", 0.0) for entry in stats.values())
    lines = [
        "You are Moodito, an assistant that analyses a person's facial "
        "expressions captured from their webcam over time.",
        "",
        f"Data collected from {format_datetime(start)} to {end_text}.",
        f"Total tracked time: {format_duration(total)}.",
    ]
    if activity:
        lines += [
            "",
            "The user described their activity during this period as follows:",
            activity,
        ]
    lines += [
        "",
        "Time spent in each detected state "
        "(state: duration, share of total, distinct occurrences):",
    ]
    for key in STAT_KEYS:
        entry = stats.get(key, {"seconds": 0.0, "count": 0})
        seconds = entry.get("seconds", 0.0)
        pct = (seconds / total * 100.0) if total else 0.0
        lines.append(
            f"- {key}: {format_duration(seconds)}, "
            f"{pct:.0f}%, {entry.get('count', 0)} occurrences"
        )
    lines += [
        "",
        "Hourly activity (tracked time per hour of day):",
        _format_hourly_durations(hourly_activity),
        "",
        "Per-emotion breakdown by hour of day:",
    ]
    for key in STAT_KEYS:
        row = hourly_emotion.get(key)
        if row and any(v > 0 for v in row):
            lines.append(f"- {key}: {_format_hourly_durations(row)}")
    lines += [
        "",
        "Using the full details above, write a detailed yet friendly report on "
        "this person's mood and emotional patterns over the period. Cover the "
        "dominant emotions, how their mood shifted across the day, the balance "
        "of positive versus negative states, and any notable patterns.",
    ]
    if activity:
        lines.append(
            "Take into account the user's described activity and relate their "
            "emotional patterns to what they were doing."
        )
    lines.append(
        "Finish with a few gentle, practical wellbeing suggestions. "
        "Reply in plain text without markdown."
    )
    return "\n".join(lines)


# Cached ObjC handler class for the in-dialog "Test" button (defined lazily so
# AppKit is only imported when the GUI is actually used, and only registered
# with the Objective-C runtime once).
_AI_TEST_HANDLER_CLASS = None


def _ai_test_handler_class():
    """Return (creating once) the NSObject subclass backing the Test button."""
    global _AI_TEST_HANDLER_CLASS
    if _AI_TEST_HANDLER_CLASS is not None:
        return _AI_TEST_HANDLER_CLASS
    from AppKit import NSObject

    class _AITestHandler(NSObject):
        def runTest_(self, _sender) -> None:
            try:
                self.app._run_ai_connection_test(
                    self.provider, self.fields, self.status
                )
            except Exception:  # noqa: BLE001 - never let a UI glitch crash
                pass

        def clearProvider_(self, _sender) -> None:
            try:
                self.app._clear_ai_provider_in_dialog(
                    self.provider, self.fields, self.status
                )
            except Exception:  # noqa: BLE001 - never let a UI glitch crash
                pass

    _AI_TEST_HANDLER_CLASS = _AITestHandler
    return _AITestHandler


# Lazily-created NSObject subclass backing the Mood Tip window's buttons.
_MOOD_TIP_HANDLER_CLASS = None


def _mood_tip_handler_class():
    """Return (creating once) the NSObject subclass backing the Mood Tip window."""
    global _MOOD_TIP_HANDLER_CLASS
    if _MOOD_TIP_HANDLER_CLASS is not None:
        return _MOOD_TIP_HANDLER_CLASS
    from AppKit import NSObject

    class _MoodTipHandler(NSObject):
        def generate_(self, _sender) -> None:
            try:
                self.app._start_mood_report(self)
            except Exception:  # noqa: BLE001 - never let a UI glitch crash
                pass

        def savePdf_(self, _sender) -> None:
            try:
                self.app._save_mood_report_pdf(self)
            except Exception:  # noqa: BLE001 - never let a UI glitch crash
                pass

        def showResult_(self, result) -> None:
            try:
                self.app._finish_mood_report(self, result)
            except Exception:  # noqa: BLE001 - never let a UI glitch crash
                pass

    _MOOD_TIP_HANDLER_CLASS = _MoodTipHandler
    return _MoodTipHandler


# Lazily-created target for bounded numeric fields and steppers.
_BOUNDED_STEPPER_HANDLER_CLASS = None


def _bounded_stepper_handler_class():
    """Return the NSObject subclass that synchronizes bounded counters."""
    global _BOUNDED_STEPPER_HANDLER_CLASS
    if _BOUNDED_STEPPER_HANDLER_CLASS is not None:
        return _BOUNDED_STEPPER_HANDLER_CLASS
    from AppKit import NSObject

    class _BoundedStepperHandler(NSObject):
        def stepperChanged_(self, sender) -> None:
            index = int(sender.tag())
            self.fields[index].setIntegerValue_(sender.integerValue())

        def fieldChanged_(self, sender) -> None:
            index = int(sender.tag())
            value = max(0, min(self.maximums[index], int(sender.integerValue())))
            sender.setIntegerValue_(value)
            self.steppers[index].setIntegerValue_(value)

        def triggerChanged_(self, sender) -> None:
            selected = int(sender.selectedSegment())
            for index, panel in enumerate(self.trigger_panels):
                panel.setHidden_(index != selected)

    _BOUNDED_STEPPER_HANDLER_CLASS = _BoundedStepperHandler
    return _BoundedStepperHandler


_NOTIFICATION_SETTINGS_HANDLER_CLASS = None


def _notification_settings_handler_class():
    """Return the target that manages notification settings master controls."""
    global _NOTIFICATION_SETTINGS_HANDLER_CLASS
    if _NOTIFICATION_SETTINGS_HANDLER_CLASS is not None:
        return _NOTIFICATION_SETTINGS_HANDLER_CLASS
    from AppKit import NSObject

    class _NotificationSettingsHandler(NSObject):
        def _update_summary(self) -> None:
            enabled = sum(bool(control.state()) for control in self.controls)
            self.summary.setStringValue_(
                f"{enabled} of {len(self.controls)} notifications enabled"
            )

        def toggleChanged_(self, _sender) -> None:
            self._update_summary()

        def enableAll_(self, _sender) -> None:
            for control in self.controls:
                control.setState_(1)
            self._update_summary()

        def disableAll_(self, _sender) -> None:
            for control in self.controls:
                control.setState_(0)
            self._update_summary()

    _NOTIFICATION_SETTINGS_HANDLER_CLASS = _NotificationSettingsHandler
    return _NotificationSettingsHandler


def write_report_pdf(report_text: str, meta: dict | None, url) -> bool:
    """Write a styled mood-report PDF to ``url`` (best-effort).

    Builds a rich, branded cover header (Moodito icon, generation date, date
    range, total tracked time, a per-emotion breakdown table and the AI
    provider/model) followed by the report body, then runs a non-interactive
    print operation that saves directly to the given file URL. Pagination is
    handled by the print system.
    """
    try:
        from AppKit import (
            NSPrintInfo,
            NSPrintJobDisposition,
            NSPrintJobSavingURL,
            NSPrintOperation,
            NSPrintSaveJob,
            NSTextView,
        )
        from Foundation import NSMakeRect, NSMakeSize, NSMutableDictionary

        info_dict = NSMutableDictionary.dictionary()
        info_dict[NSPrintJobDisposition] = NSPrintSaveJob
        info_dict[NSPrintJobSavingURL] = url
        print_info = NSPrintInfo.alloc().initWithDictionary_(info_dict)
        # Custom print dictionaries default to zero margins, which lets text
        # spill past the printer's imageable area and get clipped. Set sensible
        # margins so the content sits comfortably inside the page.
        margin = 54.0
        print_info.setLeftMargin_(margin)
        print_info.setRightMargin_(margin)
        print_info.setTopMargin_(margin)
        print_info.setBottomMargin_(margin)
        # Anchor content to the top-left; otherwise a short final page is
        # vertically centred, so a continuation page would not start at the top.
        print_info.setVerticallyCentered_(False)
        print_info.setHorizontallyCentered_(False)

        page_width = (
            print_info.paperSize().width
            - print_info.leftMargin()
            - print_info.rightMargin()
        )
        body = _build_report_attributed_string(report_text, meta or {}, page_width)

        text_view = NSTextView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, page_width, 10.0)
        )
        text_view.setHorizontallyResizable_(False)
        text_view.setVerticallyResizable_(True)
        text_view.setMaxSize_(NSMakeSize(page_width, 1.0e7))
        text_view.textContainer().setContainerSize_(NSMakeSize(page_width, 1.0e7))
        text_view.textContainer().setWidthTracksTextView_(True)
        text_view.textStorage().setAttributedString_(body)
        text_view.sizeToFit()

        operation = NSPrintOperation.printOperationWithView_printInfo_(
            text_view, print_info
        )
        operation.setShowsPrintPanel_(False)
        operation.setShowsProgressPanel_(False)
        return bool(operation.runOperation())
    except Exception:  # noqa: BLE001 - never let PDF export crash the app
        return False


def _pdf_brand_badge_image(size: float = 72.0):
    """Compose a coloured brand badge (accent rounded square + Moodito glyph).

    The bundled ``moodito.png`` is a white menu-bar glyph on transparency, so it
    is invisible on white paper. Drawing it on an accent-coloured rounded badge
    makes a crisp, visible logo for the PDF header. Returns an ``NSImage`` or
    ``None`` if the glyph cannot be loaded.
    """
    from AppKit import NSBezierPath, NSColor, NSImage
    from Foundation import NSMakeRect, NSMakeSize

    glyph = NSImage.alloc().initWithContentsOfFile_(resource_path(MENUBAR_ICON))
    if glyph is None or not glyph.isValid():
        return None
    r, g, b = PDF_ACCENT_RGB
    badge = NSImage.alloc().initWithSize_(NSMakeSize(size, size))
    badge.lockFocus()
    NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, 1.0).set()
    radius = size * 0.26
    NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
        NSMakeRect(0.0, 0.0, size, size), radius, radius
    ).fill()
    inset = size * 0.15
    glyph.drawInRect_(NSMakeRect(inset, inset, size - 2 * inset, size - 2 * inset))
    badge.unlockFocus()
    return badge


def _pdf_icon_attributed_string(centered_style):
    """Return a centred brand-badge attributed string, or None if unavailable."""
    try:
        from AppKit import (
            NSMutableAttributedString,
            NSParagraphStyleAttributeName,
            NSTextAttachment,
            NSTextAttachmentCell,
        )
        from Foundation import NSAttributedString

        badge = _pdf_brand_badge_image()
        if badge is None:
            return None
        cell = NSTextAttachmentCell.alloc().initImageCell_(badge)
        attachment = NSTextAttachment.alloc().init()
        attachment.setAttachmentCell_(cell)
        icon_str = NSMutableAttributedString.alloc().initWithAttributedString_(
            NSAttributedString.attributedStringWithAttachment_(attachment)
        )
        icon_str.addAttribute_value_range_(
            NSParagraphStyleAttributeName, centered_style, (0, icon_str.length())
        )
        return icon_str
    except Exception:  # noqa: BLE001 - the icon is decorative; skip on failure
        return None


def _append_pdf_summary(append, para, meta, accent, ink):
    """Append the bold label/value summary rows to the report's header."""
    from AppKit import NSFont

    summary = [
        ("DATE RANGE",
         f"{meta.get('range_start', '—')}  →  {meta.get('range_end', '—')}"),
        ("FACE-SCANNING TIME", meta.get("total_duration", "—")),
        ("AI PROVIDER", f"{meta.get('provider', '—')}  ·  {meta.get('model') or '—'}"),
    ]
    label_font = NSFont.boldSystemFontOfSize_(9.0)
    value_font = NSFont.systemFontOfSize_(13.0)
    for label, value in summary:
        append(f"{label}\n", label_font, accent, para(setParagraphSpacing_=1.0), kern=1.5)
        append(f"{value}\n", value_font, ink, para(setParagraphSpacing_=10.0))


def _append_pdf_emotion_table(append, para, make_tabs, meta, accent, muted, ink):
    """Append the per-emotion breakdown table to the report's header."""
    from AppKit import NSFont

    append(
        "Emotional Breakdown\n",
        NSFont.boldSystemFontOfSize_(15.0),
        accent,
        para(setParagraphSpacing_=8.0),
    )
    header = para(setParagraphSpacing_=4.0)
    header.setTabStops_(make_tabs())
    append(
        "Emotion\tTimes\tShare\tDuration\n",
        NSFont.boldSystemFontOfSize_(9.5),
        muted,
        header,
        kern=0.5,
    )
    emotions = meta.get("emotions") or []
    if not emotions:
        append(
            "No emotions were recorded in this period.\n",
            NSFont.systemFontOfSize_(12.0),
            muted,
            para(setParagraphSpacing_=5.0),
        )
        return
    row_font = NSFont.systemFontOfSize_(12.5)
    for emo in emotions:
        row = para(setParagraphSpacing_=5.0)
        row.setTabStops_(make_tabs())
        line = (
            f"{emo.get('emoji', '')}  {emo.get('name', '')}\t"
            f"{emo.get('count', 0)}\t"
            f"{emo.get('pct', 0.0):.0f}%\t"
            f"{emo.get('duration', '—')}\n"
        )
        append(line, row_font, ink, row)

    # Σ totals row, separated by a thin rule and shown in bold accent.
    totals = meta.get("totals") or {}
    total_row = para(setParagraphSpacingBefore_=6.0, setParagraphSpacing_=5.0)
    total_row.setTabStops_(make_tabs())
    total_line = (
        f"Σ  Total\t"
        f"{totals.get('count', 0)}\t"
        f"{totals.get('pct', 0.0):.0f}%\t"
        f"{totals.get('duration', '—')}\n"
    )
    append(total_line, NSFont.boldSystemFontOfSize_(12.5), accent, total_row)


def _build_report_attributed_string(report_text: str, meta: dict, page_width: float):
    """Build the styled ``NSAttributedString`` for the mood-report PDF.

    Lays out a branded header (icon, title, metadata, per-emotion table) above
    the report body. ``page_width`` is the printable content width, used to
    place the right-aligned table columns.
    """
    from AppKit import (
        NSCenterTextAlignment,
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSKernAttributeName,
        NSMutableAttributedString,
        NSMutableParagraphStyle,
        NSParagraphStyleAttributeName,
        NSRightTextAlignment,
        NSTextTab,
    )
    from Foundation import NSAttributedString

    r, g, b = PDF_ACCENT_RGB
    accent = NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, 1.0)
    ink = NSColor.colorWithCalibratedWhite_alpha_(0.12, 1.0)
    muted = NSColor.colorWithCalibratedWhite_alpha_(0.45, 1.0)
    hairline = NSColor.colorWithCalibratedWhite_alpha_(0.80, 1.0)

    out = NSMutableAttributedString.alloc().init()

    def para(**kwargs):
        style = NSMutableParagraphStyle.alloc().init()
        for setter, value in kwargs.items():
            getattr(style, setter)(value)
        return style

    def append(text, font, color, style=None, kern=None):
        attrs = {NSFontAttributeName: font, NSForegroundColorAttributeName: color}
        if style is not None:
            attrs[NSParagraphStyleAttributeName] = style
        if kern is not None:
            attrs[NSKernAttributeName] = kern
        out.appendAttributedString_(
            NSAttributedString.alloc().initWithString_attributes_(text, attrs)
        )

    def rule(spacing_before=4.0, spacing_after=14.0):
        append(
            "\u00a0\n",
            NSFont.systemFontOfSize_(0.6),
            hairline,
            para(
                setParagraphSpacingBefore_=spacing_before,
                setParagraphSpacing_=spacing_after,
                setLineHeightMultiple_=0.4,
            ),
        )

    def make_tabs():
        cols = (page_width * 0.58, page_width * 0.76, page_width * 0.96)
        return [
            NSTextTab.alloc().initWithTextAlignment_location_options_(
                NSRightTextAlignment, loc, {}
            )
            for loc in cols
        ]

    centered = para(setAlignment_=NSCenterTextAlignment, setParagraphSpacing_=2.0)

    # Centred Moodito icon at the very top.
    icon_str = _pdf_icon_attributed_string(centered)
    if icon_str is not None:
        out.appendAttributedString_(icon_str)
        append("\n", NSFont.systemFontOfSize_(6.0), ink, centered)

    # Brand wordmark + report title.
    append("MOODITO\n", NSFont.boldSystemFontOfSize_(13.0), accent, centered, kern=4.0)
    append("Mood Report\n", NSFont.boldSystemFontOfSize_(30.0), ink, centered)
    append(
        f"Generated {meta.get('generated', '—')}\n",
        NSFont.systemFontOfSize_(10.5),
        muted,
        para(setAlignment_=NSCenterTextAlignment, setParagraphSpacingBefore_=2.0,
             setParagraphSpacing_=14.0),
    )

    rule()
    _append_pdf_summary(append, para, meta, accent, ink)
    rule()
    _append_pdf_emotion_table(append, para, make_tabs, meta, accent, muted, ink)
    rule(spacing_before=10.0, spacing_after=16.0)

    # The report body itself.
    append(
        "Your Wellbeing Report\n",
        NSFont.boldSystemFontOfSize_(15.0),
        accent,
        para(setParagraphSpacing_=8.0),
    )
    append(
        str(report_text),
        NSFont.systemFontOfSize_(12.0),
        ink,
        para(setParagraphSpacing_=8.0, setLineHeightMultiple_=1.18),
    )
    return out


def load_stats() -> tuple[dict, str | None]:
    """Load persisted statistics and the tracking start timestamp.

    Returns (per-emotion stats normalised for all emotions, started_at iso str).
    """
    raw: dict = {}
    try:
        with open(STATS_PATH, encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            raw = loaded
    except (OSError, ValueError):
        pass
    # Support both the wrapped format and the older flat emotion-only format.
    emotions_raw = raw.get("emotions") if isinstance(raw.get("emotions"), dict) else raw
    started_at = raw.get("started_at") if isinstance(raw.get("started_at"), str) else None
    stats = {}
    for emotion in STAT_KEYS:
        entry = emotions_raw.get(emotion) if isinstance(emotions_raw.get(emotion), dict) else {}
        stats[emotion] = {
            "seconds": float(entry.get("seconds", 0.0)),
            "count": int(entry.get("count", 0)),
        }
    return stats, started_at


def save_stats(stats: dict, started_at: str | None) -> None:
    """Persist statistics and start timestamp to disk (best-effort)."""
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(STATS_PATH, "w", encoding="utf-8") as fh:
            json.dump({"started_at": started_at, "emotions": stats}, fh)
    except OSError:
        pass


def format_datetime(value: datetime) -> str:
    """Format a datetime as 'Jun 21, 2026 22:10'."""
    return value.strftime("%b %d, %Y %H:%M")


def format_timestamp(iso: str | None) -> str:
    """Format an ISO timestamp as 'Jun 21, 2026 22:10' (best-effort)."""
    if not iso:
        return "—"
    try:
        return format_datetime(datetime.fromisoformat(iso))
    except ValueError:
        return iso


def parse_iso_datetime(text: str | None) -> datetime | None:
    """Parse an ISO timestamp into a datetime, or None if it is invalid."""
    try:
        return datetime.fromisoformat(text)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def parse_datetime_input(text: str | None) -> datetime | None:
    """Parse a user-entered date/time into a datetime, or None if invalid.

    Accepts 'YYYY-MM-DD HH:MM[:SS]' (space or 'T' separator) and 'YYYY-MM-DD'.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    candidate = cleaned.replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(candidate, fmt)
        except ValueError:
            continue
    return parse_iso_datetime(cleaned)


def parse_datetime_range(
    text: str | None,
) -> tuple[datetime | None, datetime | None] | None:
    """Parse a 'START to END' range into (start, end), or None if invalid.

    The two ends may be separated by ' to ', '→', '–', '—' or '..'. A start of
    'begin' yields ``None``, meaning the "Since" (data start) datetime. An end
    of 'now' (or an empty end) yields ``None``, meaning a live window.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    for sep in (" to ", "→", "–", "—", ".."):
        if sep in cleaned:
            left, right = cleaned.split(sep, 1)
            break
    else:
        return None
    left = left.strip()
    if left.lower() == "begin":
        start: datetime | None = None
    else:
        start = parse_datetime_input(left)
        if start is None:
            return None
    right = right.strip()
    if right.lower() in ("", "now"):
        return start, None
    end = parse_datetime_input(right)
    if end is None:
        return None
    return start, end


def format_bytes(num: int) -> str:
    """Format a byte count as a compact human string (e.g. '1.2 KB')."""
    size = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def stats_file_size() -> int:
    """Return the size in bytes of the persisted statistics file (0 if absent)."""
    try:
        return os.path.getsize(STATS_PATH)
    except OSError:
        return 0


def raw_file_size() -> int:
    """Return the size in bytes of the raw detection log (0 if absent)."""
    try:
        return os.path.getsize(RAW_PATH)
    except OSError:
        return 0


def append_raw_samples(rows: list[tuple]) -> bool:
    """Append raw detection samples to the raw CSV log.

    Writes the column-label header row the first time the file is created and
    returns whether all rows were written successfully.
    """
    if not rows:
        return True
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        write_header = not os.path.exists(RAW_PATH) or os.path.getsize(RAW_PATH) == 0
        with open(RAW_PATH, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(RAW_HEADER)
            writer.writerows(rows)
        return True
    except OSError:
        return False


def format_duration(seconds: float) -> str:
    """Format a duration as a compact human string (e.g. '1h 03m', '2m 05s')."""
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_privacy_delay(seconds: int) -> str:
    """Format a Privacy delay with all H/M/S components, or Disabled for zero."""
    if seconds == 0:
        return "Disabled"
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}h {minutes}m {secs}s"


# Hourly activity chart: a small text bar chart of app usage per hour of day.
# The x axis ticks at 0, 3, 6, …, 24; each column is one hour (0–23).
ACTIVITY_AXIS = "0  3  6  9  12 15 18 21 24"
ACTIVITY_BLOCKS = " ▁▂▃▄▅▆▇█"  # 0 (empty) … 8 (full) eighths


def render_activity_sparkline(hourly: list[float], width: int = 24) -> str:
    """Render per-hour usage seconds as a single monospaced sparkline row.

    The 24 hour-of-day buckets become 24 columns; bar heights are scaled to the
    busiest hour. Empty hours render as a blank column.
    """
    values = [(hourly[i] if i < len(hourly) else 0.0) for i in range(width)]
    peak = max(values) if values else 0.0
    if peak <= 0:
        return " " * width
    cells = []
    for v in values:
        if v <= 0:
            cells.append(" ")
            continue
        level = max(1, min(8, int(round(v / peak * 8))))
        cells.append(ACTIVITY_BLOCKS[level])
    return "".join(cells)


# Emotion heatmap: per-emotion (rows) × hour-of-day (columns) usage intensity.
# Cells shade from empty → light → solid based on duration within the hour.
HEAT_SHADES = " ░▒▓█"  # 0 (empty) … 4 (solid)


def render_emotion_heatmap(
    heat: dict[str, list[float]], keys: list[str], width: int = 24
) -> list[str]:
    """Render an emotion×hour heatmap as one shaded row string per key.

    Intensities are scaled to the busiest single cell across the whole map so
    shades are comparable between emotions. Empty cells render as blanks.
    """
    peak = max((max(row, default=0.0) for row in heat.values()), default=0.0)
    rows = []
    for key in keys:
        hours = heat.get(key, [])
        cells = []
        for i in range(width):
            v = hours[i] if i < len(hours) else 0.0
            if v <= 0 or peak <= 0:
                cells.append(HEAT_SHADES[0])
            else:
                level = max(1, min(4, int(round(v / peak * 4))))
                cells.append(HEAT_SHADES[level])
        rows.append("".join(cells))
    return rows


def set_monospaced_title(item, text: str) -> None:
    """Set a menu item's title in a monospaced font so columns stay aligned.

    Falls back to a plain title if AppKit is unavailable (non-bundled run).
    """
    try:
        from AppKit import NSFont, NSFontAttributeName
        from Foundation import NSAttributedString

        font = NSFont.monospacedSystemFontOfSize_weight_(
            NSFont.systemFontSize(), 0.0
        )
        attributed = NSAttributedString.alloc().initWithString_attributes_(
            text, {NSFontAttributeName: font}
        )
        item._menuitem.setAttributedTitle_(attributed)
    except Exception:  # noqa: BLE001 - optional AppKit dependency
        item.title = text


def set_symbol_icon(item, symbol_name: str) -> None:
    """Give a menu item a monochrome SF Symbol icon (template image).

    Template images render in a single colour that automatically adapts to the
    menu's light/dark appearance, so the icons stay monochrome. Best-effort: if
    AppKit/SF Symbols are unavailable (non-macOS or older macOS), the item is
    left unchanged.
    """
    try:
        from AppKit import NSImage

        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            symbol_name, None
        )
        if image is None:
            return
        image.setTemplate_(True)
        item._menuitem.setImage_(image)
    except Exception:  # noqa: BLE001 - optional AppKit dependency
        pass


# Cache of rendered emoji/symbol images so each is drawn only once.
_EMOJI_IMAGE_CACHE: dict[str, object] = {}


def set_emoji_icon(item, text: str, size: float = 14.0) -> None:
    """Render a short string (emoji) to a small colour image used as the item's
    icon, so it sits in the menu's image gutter and the title stays aligned.

    Using the image gutter (instead of putting the emoji in the title text)
    keeps every row's title at the same x regardless of emoji glyph width.
    Best-effort: a no-op if AppKit is unavailable.
    """
    if not text:
        return
    try:
        cached = _EMOJI_IMAGE_CACHE.get(text)
        if cached is None:
            from AppKit import NSFont, NSFontAttributeName, NSImage
            from Foundation import NSAttributedString

            font = NSFont.systemFontOfSize_(size)
            attributed = NSAttributedString.alloc().initWithString_attributes_(
                text, {NSFontAttributeName: font}
            )
            measured = attributed.size()
            width = max(1.0, float(measured.width))
            height = max(1.0, float(measured.height))
            image = NSImage.alloc().initWithSize_((width, height))
            image.lockFocus()
            attributed.drawAtPoint_((0.0, 0.0))
            image.unlockFocus()
            _EMOJI_IMAGE_CACHE[text] = image
            cached = image
        item._menuitem.setImage_(cached)
    except Exception:  # noqa: BLE001 - optional AppKit dependency
        pass


def set_spacer_icon(item, width: float = 19.0, height: float = 14.0) -> None:
    """Give a menu item a transparent image so its title aligns in the image
    gutter with rows that have a real emoji/symbol icon. Best-effort no-op."""
    try:
        from AppKit import NSImage

        image = NSImage.alloc().initWithSize_((width, height))
        item._menuitem.setImage_(image)
    except Exception:  # noqa: BLE001 - optional AppKit dependency
        pass


def request_camera_access() -> None:
    """Trigger the macOS camera permission prompt on the main thread.

    OpenCV opens the camera on a background thread, where macOS will not show
    the TCC authorization dialog. Asking AVFoundation explicitly (from the main
    thread, at startup) makes the prompt appear so the user can grant access.
    Best-effort: if AVFoundation is unavailable, the worker still retries.
    """
    if camera_authorization_status() != 0:
        # Only the "not determined" state (0) can show a prompt.
        return
    try:
        import AVFoundation  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - optional dependency / non-bundled run
        return
    AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
        AVFoundation.AVMediaTypeVideo, lambda _granted: None
    )


def camera_authorization_status() -> int | None:
    """Return the AVFoundation camera authorization status, or None if unknown.

    0 = not determined, 1 = restricted, 2 = denied, 3 = authorized.
    """
    try:
        import AVFoundation  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - optional dependency / non-bundled run
        return None
    return AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(
        AVFoundation.AVMediaTypeVideo
    )


def open_camera_settings() -> None:
    """Open System Settings at the Privacy > Camera pane."""
    subprocess.run(
        ["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"],
        check=False,
    )


def _run_osascript(*statements: str) -> tuple[bool, str]:
    """Run AppleScript statements and return ``(succeeded, stdout)``."""
    command = ["/usr/bin/osascript"]
    for statement in statements:
        command.extend(["-e", statement])
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False, ""
    return result.returncode == 0, result.stdout.strip()


def lock_screen_for_privacy() -> bool:
    """Lock the current macOS session through the native login service."""
    try:
        login_framework = ctypes.CDLL(
            "/System/Library/PrivateFrameworks/login.framework/Versions/A/login"
        )
        lock_screen = login_framework.SACLockScreenImmediate
        lock_screen.argtypes = []
        lock_screen.restype = None
        lock_screen()
        return True
    except (AttributeError, OSError):
        return False


def _screen_brightness_api():
    """Load the native functions used to read and change display brightness."""
    core_graphics = ctypes.CDLL(
        "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
    )
    display_services = ctypes.CDLL(
        "/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices"
    )
    get_online_displays = core_graphics.CGGetOnlineDisplayList
    get_online_displays.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    get_online_displays.restype = ctypes.c_int32
    get_brightness = display_services.DisplayServicesGetBrightness
    get_brightness.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
    get_brightness.restype = ctypes.c_int32
    set_brightness = display_services.DisplayServicesSetBrightness
    set_brightness.argtypes = [ctypes.c_uint32, ctypes.c_float]
    set_brightness.restype = ctypes.c_int32
    return get_online_displays, get_brightness, set_brightness


def _online_display_ids(get_online_displays) -> tuple[int, ...]:
    """Return the Core Graphics IDs of all online displays."""
    count = ctypes.c_uint32()
    if get_online_displays(0, None, ctypes.byref(count)) != 0 or count.value == 0:
        return ()
    display_ids = (ctypes.c_uint32 * count.value)()
    actual_count = ctypes.c_uint32()
    if (
        get_online_displays(count.value, display_ids, ctypes.byref(actual_count))
        != 0
    ):
        return ()
    return tuple(
        int(display_ids[index])
        for index in range(min(count.value, actual_count.value))
    )


def dim_screens_for_privacy() -> tuple[ScreenBrightnessState, ...]:
    """Set every supported online display to zero and return prior levels."""
    try:
        get_online_displays, get_brightness, set_brightness = _screen_brightness_api()
        display_ids = _online_display_ids(get_online_displays)
    except (AttributeError, OSError, ctypes.ArgumentError):
        return ()

    states = []
    for display_id in display_ids:
        level = ctypes.c_float()
        try:
            if get_brightness(display_id, ctypes.byref(level)) != 0:
                continue
            if set_brightness(display_id, 0.0) != 0:
                continue
        except (OSError, ctypes.ArgumentError):
            continue
        states.append(ScreenBrightnessState(display_id=display_id, level=level.value))
    return tuple(states)


def restore_screen_brightness(state: ScreenBrightnessState) -> bool:
    """Restore a display brightness level captured by Privacy."""
    try:
        _get_online_displays, _get_brightness, set_brightness = _screen_brightness_api()
        return set_brightness(state.display_id, state.level) == 0
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False


def _capture_audio_state(microphone: bool, speakers: bool) -> AudioState | None:
    """Read the current macOS audio state for the channels Privacy will mute."""
    ok, output = _run_osascript(
        "set audioSettings to get volume settings",
        "return ((output volume of audioSettings) as text) & \",\" & "
        "((output muted of audioSettings) as text) & \",\" & "
        "((input volume of audioSettings) as text)",
    )
    if not ok:
        return None
    try:
        output_volume_text, output_muted_text, input_volume_text = output.split(",")
        return AudioState(
            input_volume=int(input_volume_text) if microphone else None,
            output_volume=int(output_volume_text) if speakers else None,
            output_muted=(output_muted_text.lower() == "true") if speakers else None,
        )
    except (TypeError, ValueError):
        return None


def restore_audio_state(state: AudioState) -> bool:
    """Restore audio values previously captured by :func:`mute_audio_for_privacy`."""
    statements = []
    if state.input_volume is not None:
        statements.append(f"set volume input volume {state.input_volume}")
    if state.output_volume is not None:
        statements.append(f"set volume output volume {state.output_volume}")
        statements.append(
            "set volume with output muted"
            if state.output_muted
            else "set volume without output muted"
        )
    if not statements:
        return True
    restored, _output = _run_osascript(*statements)
    return restored


def mute_audio_for_privacy(
    microphone: bool, speakers: bool
) -> PrivacyMuteResult | None:
    """Mute selected channels and retain the state needed for restoration."""
    if not microphone and not speakers:
        return None
    state = _capture_audio_state(microphone, speakers)
    if state is None:
        return None
    statements = []
    if microphone:
        statements.append("set volume input volume 0")
    if speakers:
        statements.append("set volume with output muted")
    muted, _output = _run_osascript(*statements)
    if muted:
        return PrivacyMuteResult(state, applied=True)
    if restore_audio_state(state):
        return None
    return PrivacyMuteResult(state, applied=False)


class FaceWorker(threading.Thread):
    """Background thread: capture frames and infer the current emotion."""

    def __init__(self, camera_index: int = 0) -> None:
        super().__init__(daemon=True)
        self._camera_index = camera_index
        self._stop = threading.Event()
        self._capture_active = threading.Event()
        self._capture_active.set()
        self._lock = threading.Lock()
        self._result = EmotionResult("neutral", 0.0)
        self._error: str | None = None
        self._ready = False
        self._sensitivity: dict[str, str] = {}
        self._gestures = dict(DEFAULT_GESTURES)
        self._gesture_require_command = DEFAULT_REQUIRE_COMMAND
        self._gestures_active = True
        self._gesture_detector = GestureDetector(self._gestures)
        self._gesture_events: list[str] = []
        self._pending_system_gesture: str | None = None
        self._gesture_face_lost_since: float | None = None
        self._timestamp_ms = 0

    @property
    def result(self) -> EmotionResult:
        with self._lock:
            return self._result

    @property
    def sensitivity(self) -> dict[str, str]:
        """Per-emotion detection sensitivity used for inference."""
        with self._lock:
            return dict(self._sensitivity)

    @sensitivity.setter
    def sensitivity(self, value: dict[str, str]) -> None:
        with self._lock:
            self._sensitivity = dict(value)

    @property
    def gestures(self) -> dict[str, bool]:
        """Gesture enablement shared with the settings window."""
        with self._lock:
            return dict(self._gestures)

    @gestures.setter
    def gestures(self, value: dict[str, bool]) -> None:
        with self._lock:
            self._gestures = {
                key: value.get(key, DEFAULT_GESTURES[key]) is True
                for key in GESTURE_KEYS
            }
            self._gesture_detector.set_enabled(self._gestures)
            self._pending_system_gesture = None

    @property
    def gesture_require_command(self) -> bool:
        """Whether a physical Command key must activate gesture recognition."""
        with self._lock:
            return self._gesture_require_command

    @gesture_require_command.setter
    def gesture_require_command(self, required: bool) -> None:
        with self._lock:
            self._gesture_require_command = required
            self._pending_system_gesture = None
            self._gesture_face_lost_since = None
            self._gesture_detector.reset()

    def consume_gesture_events(self) -> tuple[str, ...]:
        """Return and clear gestures recognised since the last UI refresh."""
        with self._lock:
            events = tuple(self._gesture_events)
            self._gesture_events.clear()
            return events

    def set_gestures_active(self, active: bool) -> None:
        """Enable recognition, resetting partial gestures when suspended."""
        with self._lock:
            self._gestures_active = active
            if not active:
                self._gesture_events.clear()
                self._pending_system_gesture = None
                self._gesture_face_lost_since = None
                self._gesture_detector.reset()

    def _update_gesture(
        self,
        blendshapes: dict[str, float],
        pose: tuple[float, float] | None,
        *,
        single_face: bool = True,
    ) -> None:
        with self._lock:
            if not self._gestures_active or not any(self._gestures.values()):
                self._pending_system_gesture = None
                self._gesture_face_lost_since = None
                self._gesture_detector.reset()
                return
            if not single_face:
                self._handle_missing_gesture_face(time.monotonic())
                return
            self._gesture_face_lost_since = None
            activation_active = (
                command_key_down() if self._gesture_require_command else True
            )
            if self._pending_system_gesture is not None:
                if not activation_active:
                    self._gesture_events.append(self._pending_system_gesture)
                    self._pending_system_gesture = None
                    self._gesture_detector.reset()
                return
            event = self._gesture_detector.update(
                time.monotonic(),
                activation_active,
                blendshapes,
                pose,
            )
            if event is not None:
                if (
                    self._gesture_require_command
                    and event in SYSTEM_EVENT_GESTURES
                ):
                    self._pending_system_gesture = event
                else:
                    self._gesture_events.append(event)

    def _handle_missing_gesture_face(self, timestamp: float) -> None:
        self._pending_system_gesture = None
        if self._gesture_face_lost_since is None:
            self._gesture_face_lost_since = timestamp
        missing_for = timestamp - self._gesture_face_lost_since
        preserve_baseline = (
            not self._gesture_require_command
            and missing_for < GESTURE_FACE_LOSS_GRACE_SECONDS
        )
        self._gesture_detector.reset(
            preserve_pose_baseline=preserve_baseline,
        )

    @property
    def ready(self) -> bool:
        """True once the first frame has been processed (startup complete)."""
        with self._lock:
            return self._ready

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def capture_active(self) -> bool:
        """Whether the worker should own and read from the camera."""
        return self._capture_active.is_set()

    def set_paused(self, paused: bool) -> None:
        """Release the camera while paused and reopen it after resume."""
        if paused:
            self._capture_active.clear()
        else:
            self._capture_active.set()

    def _set_result(self, result: EmotionResult) -> None:
        with self._lock:
            self._result = result
            self._error = None
            self._ready = True

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._error = message
            self._gesture_events.clear()
            self._pending_system_gesture = None
            self._gesture_face_lost_since = None
            self._gesture_detector.reset()

    def stop(self) -> None:
        self._stop.set()
        self._capture_active.set()

    def run(self) -> None:
        try:
            ensure_model()
        except Exception as exc:  # noqa: BLE001 - surface any download failure
            self._set_error(f"model download failed: {exc}")
            return

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=MAX_DETECTED_FACES,
            running_mode=vision.RunningMode.VIDEO,
        )

        try:
            landmarker_context = vision.FaceLandmarker.create_from_options(options)
        except Exception:  # noqa: BLE001 - retry once with a fresh model file
            try:
                os.remove(MODEL_PATH)
            except OSError:
                pass
            try:
                ensure_model()
                landmarker_context = vision.FaceLandmarker.create_from_options(options)
            except Exception as exc:  # noqa: BLE001 - surface initialization failure
                self._set_error(f"model initialization failed: {exc}")
                return

        with landmarker_context as landmarker:
            while not self._stop.is_set():
                if not self._capture_active.wait(0.2):
                    continue
                if self._stop.is_set():
                    return
                cap = cv2.VideoCapture(self._camera_index)
                if not cap.isOpened():
                    cap.release()
                    self._set_error("please grant access to camera")
                    self._stop.wait(2.0)
                    continue

                self._run_capture_loop(cap, landmarker)
                cap.release()

    def _run_capture_loop(self, cap, landmarker) -> None:
        failures = 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not self._capture_active.is_set():
                return
            if not ok:
                failures += 1
                # A few read failures can be transient; many means the camera
                # was lost, so break out to reopen it.
                if failures > 10:
                    self._set_error("lost camera, reconnecting…")
                    return
                self._stop.wait(0.2)
                continue
            failures = 0

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            self._timestamp_ms += int(SAMPLE_INTERVAL * 1000)
            detection = landmarker.detect_for_video(mp_image, self._timestamp_ms)
            self._process_detection(detection)

            self._stop.wait(SAMPLE_INTERVAL)

    def _process_detection(self, detection) -> None:
        """Update emotion and gesture state from one MediaPipe result."""
        face_count = len(detection.face_blendshapes)
        multi_face_enabled = (
            self.sensitivity.get(
                MULTI_FACE_SENSITIVITY,
                DEFAULT_MULTI_FACE_SENSITIVITY,
            )
            == "on"
        )
        if face_count > 1 and multi_face_enabled:
            self._update_gesture({}, None, single_face=False)
            self._set_result(
                EmotionResult(MULTI_FACE_LABEL, 1.0, face_count=face_count)
            )
            return

        if face_count >= 1:
            scores = {
                category.category_name: category.score
                for category in detection.face_blendshapes[0]
            }
            matrices = detection.facial_transformation_matrixes
            pose = (
                pose_angles_from_matrix(matrices[0])
                if face_count == 1 and len(matrices) == 1
                else None
            )
            self._update_gesture(
                scores,
                pose,
                single_face=face_count == 1,
            )
            self._set_result(infer_emotion(scores, self.sensitivity))
            return

        self._update_gesture({}, None, single_face=False)
        self._set_result(EmotionResult(NO_FACE_LABEL, 0.0, face_count=0))


@rumps.notifications
def _handle_notification_activation(notification) -> None:
    """Route a clicked macOS notification to the running Moodito instance."""
    instance = getattr(rumps.App, "*app_instance", None)
    if isinstance(instance, MooditoApp):
        instance._show_notification_details(notification)


class MooditoApp(rumps.App):
    def __init__(self) -> None:
        super().__init__("Moodito", title="😐 neutral", quit_button=None)
        self._worker = FaceWorker()
        self._paused = False
        # Menu bar display options, restored from persisted settings:
        #   show_emojis — show the emotion emoji; when off, show the Moodito icon
        #   show_labels — show the emotion label text
        # Legacy "icon only" mode maps to both options being off.
        self._settings = load_settings()
        legacy_icon_only = bool(self._settings.get("icon_only", False))
        self._show_emojis = bool(self._settings.get("show_emojis", not legacy_icon_only))
        self._show_labels = bool(self._settings.get("show_labels", not legacy_icon_only))
        # Each Privacy transition has its own persisted notification toggle.
        self._notifications = self._load_notifications()
        self._notifications_handler = None
        self._last_notified_emotion: str | None = None
        # Per-emotion detection sensitivity, restored from settings and shared
        # with the worker thread that runs inference.
        self._sensitivity = self._load_sensitivity()
        self._worker.sensitivity = self._sensitivity
        self._gestures = self._load_gestures()
        self._worker.gestures = self._gestures
        self._gesture_require_command = self._load_gesture_require_command()
        self._worker.gesture_require_command = self._gesture_require_command
        self._gesture_accessibility_requested = False
        # Privacy actions can run after continuous no-face or multi-face states.
        # Runtime state is kept separately from persisted preferences.
        self._privacy = self._load_privacy()
        self._privacy_trigger_since: dict[str, float | None] = dict.fromkeys(
            PRIVACY_TRIGGERS
        )
        self._privacy_active_trigger: str | None = None
        self._privacy_attempted: dict[str, set[str]] = {
            trigger: set() for trigger in PRIVACY_TRIGGERS
        }
        self._privacy_audio_states: dict[str, AudioState] = {}
        self._privacy_changed_channels: set[str] = set()
        self._privacy_brightness_states: tuple[ScreenBrightnessState, ...] = ()
        self._privacy_stepper_handler = None
        # Break Timer is persisted and restarts after each reminder is dismissed.
        self._break_timer = self._load_break_timer()
        self._break_timer_elapsed = 0.0
        self._break_timer_last_update: float | None = None
        self._break_timer_no_face_since: float | None = None
        self._break_timer_waiting_for_face = False
        self._break_timer_start_pending = bool(
            self._break_timer["duration_seconds"]
        )
        self._break_timer_stepper_handler = None
        # AI provider configuration (selected service + its credentials),
        # restored from settings.
        self._ai_provider = self._load_ai_provider()
        # Mood Tip runs the LLM network call off the main thread. The report
        # is shown in a fixed-size scrollable window; the busy flag blocks
        # overlapping requests while one is in flight.
        self._llm_busy = threading.Event()
        # Strong reference to the Mood Tip window's button handler (an NSButton
        # target is not retained, so the handler must outlive the dialog).
        self._mood_tip_handler = None
        # The statistics range always starts pinned to the live, sliding
        # last-24-hours window (the manual range is not persisted across runs).
        self._stats_live_24h = True
        # Last (icon_path, title) applied to the menu bar; skips redundant
        # updates so the status item doesn't flicker every refresh tick.
        self._last_render: tuple[str | None, str | None] | None = None
        self._icon_path = resource_path(MENUBAR_ICON)
        # Persisted per-emotion usage statistics.
        self._stats, self._stats_started_at = load_stats()
        if self._stats_started_at is None:
            # First run: record when tracking began.
            self._stats_started_at = datetime.now().isoformat(timespec="seconds")
            save_stats(self._stats, self._stats_started_at)
        self._last_emotion: str | None = None
        self._ticks_since_save = 0
        # Buffered raw detection samples awaiting flush to RAW_PATH.
        self._raw_buffer: list[tuple] = []
        # Statistics are shown for a user-selectable datetime range. The end may
        # be None, meaning "now" (a live window that keeps updating). The range
        # defaults to the last 24 hours (clamped to when tracking began).
        self._stats_range_start: datetime = datetime.now()
        self._stats_range_end: datetime | None = None
        self._range_stats: dict[str, dict] = {
            key: {"seconds": 0.0, "count": 0} for key in STAT_KEYS
        }
        self._range_last_state: str | None = None
        # App-usage seconds bucketed by hour of day (0–23) over the range.
        self._hourly_activity: list[float] = [0.0] * 24
        # Per-emotion usage seconds bucketed by hour of day, over the range.
        self._hourly_emotion: dict[str, list[float]] = {
            key: [0.0] * 24 for key in STAT_KEYS
        }
        self._set_default_range()
        # Persisted Lemon Squeezy license activation (if any).
        self._license = load_license()
        self._license_active = is_license_active(self._license)
        # Guards the license fields above, which are read on the main thread
        # but mutated by background activate/deactivate/re-check threads.
        self._license_lock = threading.Lock()
        # Set while a license network call is in flight (prevents double taps).
        self._license_busy = threading.Event()
        # Pending alert text to show on the main thread after a network call.
        self._license_alert: str | None = None
        # Successful license transitions are also delivered on the main thread.
        self._license_notification_event: str | None = None
        # Set by a background license thread when the menu's license visibility
        # (and any pending alert) need to be applied on the main thread.
        self._license_dirty = threading.Event()

        # Build the live Insights submenu (charts + per-emotion table). The
        # range controls (Since/Range/Last 24 Hours) and the Download/Erase
        # actions live at the top level, around the Insights submenu.
        self._stats_menu = rumps.MenuItem("Insights")
        # Non-clickable label showing when tracking began.
        self._stats_since_item = rumps.MenuItem("Since …", callback=None)
        # Single control to pick the start and end of the window the statistics
        # are computed over (defaults to the last 24 hours).
        self._stats_range_item = rumps.MenuItem(
            "Range …", callback=self.set_stats_range
        )
        # Toggle: when on, the range is pinned to a live, sliding last-24-hours
        # window and the manual Range control is locked; when off, the user can
        # edit the Range freely.
        self._stats_live_item = rumps.MenuItem(
            "Last 24 Hours", callback=self.toggle_live_24h
        )
        self._stats_live_item.state = self._stats_live_24h
        # Hourly activity chart: usage per hour of day, x axis 0–24.
        self._stats_activity_header_item = rumps.MenuItem(
            "Activity", callback=None
        )
        self._stats_menu.add(self._stats_activity_header_item)
        self._stats_activity_item = rumps.MenuItem("activity", callback=None)
        self._stats_menu.add(self._stats_activity_item)
        self._stats_activity_axis_item = rumps.MenuItem("axis", callback=None)
        self._stats_menu.add(self._stats_activity_axis_item)
        self._stats_menu.add(None)
        # Emotion heatmap: one row per emotion, columns are hours of day.
        self._stats_heatmap_header_item = rumps.MenuItem(
            "Heatmap", callback=None
        )
        self._stats_menu.add(self._stats_heatmap_header_item)
        self._stats_heatmap_items: dict[str, rumps.MenuItem] = {}
        for key in STAT_KEYS:
            item = rumps.MenuItem(f"heat-{key}", callback=None)
            set_emoji_icon(item, STAT_EMOJI.get(key, ""))
            self._stats_menu.add(item)
            self._stats_heatmap_items[key] = item
        self._stats_heatmap_axis_item = rumps.MenuItem("heataxis", callback=None)
        self._stats_menu.add(self._stats_heatmap_axis_item)
        self._stats_menu.add(None)
        # Section label for the per-emotion breakdown table.
        self._stats_emotions_header_item = rumps.MenuItem(
            "Statistics", callback=None
        )
        self._stats_menu.add(self._stats_emotions_header_item)
        self._stats_header_item = rumps.MenuItem("Header", callback=None)
        self._stats_menu.add(self._stats_header_item)
        self._stats_items: dict[str, rumps.MenuItem] = {}
        for key in STAT_KEYS:
            item = rumps.MenuItem(key, callback=None)
            set_emoji_icon(item, STAT_EMOJI.get(key, ""))
            self._stats_menu.add(item)
            self._stats_items[key] = item
        self._stats_menu.add(None)
        self._stats_total_item = rumps.MenuItem("Total", callback=None)
        self._stats_menu.add(self._stats_total_item)
        # Download/Erase actions (added to the top level, after Insights).
        self._stats_export_item = rumps.MenuItem(
            "Download (csv)", callback=self.export_csv
        )
        self._stats_reset_item = rumps.MenuItem(
            "Erase", callback=self.reset_stats
        )

        # Buy Me a Coffee submenu: an "open page" action plus the QR code image.
        self._bmc_menu = rumps.MenuItem("Buy Me a Coffee")
        self._bmc_open_item = rumps.MenuItem(
            "Open buymeacoffee.com", callback=self.buy_me_a_coffee
        )
        self._bmc_menu.add(self._bmc_open_item)
        self._bmc_menu.add(
            rumps.MenuItem(
                "",
                icon=resource_path(BMC_QR),
                dimensions=[180, 180],
                callback=self.buy_me_a_coffee,
            )
        )

        # License submenu (Lemon Squeezy). "Activate" is shown only while
        # unlicensed; "Deactivate" only while licensed.
        self._license_menu = rumps.MenuItem("License")
        self._license_status_item = rumps.MenuItem("Status: …", callback=None)
        self._license_menu.add(self._license_status_item)
        # License details, shown only while licensed.
        self._license_key_item = rumps.MenuItem("Key: …", callback=None)
        self._license_menu.add(self._license_key_item)
        self._license_device_item = rumps.MenuItem("Device: …", callback=None)
        self._license_menu.add(self._license_device_item)
        self._license_menu.add(None)
        self._license_activate_item = rumps.MenuItem(
            "Activate License…", callback=self.activate_license_dialog
        )
        self._license_menu.add(self._license_activate_item)
        self._license_deactivate_item = rumps.MenuItem(
            "Deactivate License", callback=self.deactivate_license_action
        )
        self._license_menu.add(self._license_deactivate_item)
        self._license_restore_item = rumps.MenuItem(
            "Manage License…", callback=self.restore_license
        )
        self._license_menu.add(self._license_restore_item)
        self._license_buy_item = rumps.MenuItem(
            "Buy License…", callback=self.buy_license
        )
        self._license_menu.add(self._license_buy_item)

        # Notification preferences are configured directly before Sensitivity.
        self._notifications_menu = rumps.MenuItem(
            "Notifications…", callback=self.open_notifications_window
        )
        # Sensitivity is configured in a native NSAlert dialog (built each time
        # it is opened) — see open_sensitivity_window.
        self._sensitivity_menu = rumps.MenuItem(
            "Sensitivity…", callback=self.open_sensitivity_window
        )
        # Privacy is configured in a native NSAlert directly after Sensitivity.
        self._privacy_menu = rumps.MenuItem(
            "Privacy…", callback=self.open_privacy_window
        )
        self._gestures_menu = rumps.MenuItem(
            "Gestures…", callback=self.open_gestures_window
        )
        self._break_timer_menu = rumps.MenuItem(
            BREAK_TIMER_MENU_TITLE, callback=self.open_break_timer_window
        )
        # AI provider is configured in a native NSAlert dialog (built each time
        # it is opened) — see open_ai_provider_window. The title shows which
        # provider is currently selected.
        self._ai_provider_menu = rumps.MenuItem(
            "AI Provider…", callback=self.open_ai_provider_window
        )
        self._update_ai_provider_menu()
        # Mood Tip asks the configured AI provider for a detailed report based
        # on the raw data collected within the selected date range.
        self._mood_tip_menu = rumps.MenuItem("Mood Tip…", callback=self.mood_tip)

        # Footer row: Moodito icon + version, opening the native About window.
        self._version_item = rumps.MenuItem(
            f"Moodito {app_version()}",
            icon=resource_path(MENUBAR_ICON),
            dimensions=[18, 18],
            callback=self.open_about_window,
        )

        self.menu = [
            rumps.MenuItem("Detected: …", callback=None),
            None,
            self._stats_since_item,
            self._stats_range_item,
            self._stats_live_item,
            self._stats_menu,
            self._mood_tip_menu,
            self._ai_provider_menu,
            self._stats_export_item,
            self._stats_reset_item,
            None,
            rumps.MenuItem("Show Emojis", callback=self.toggle_emojis),
            rumps.MenuItem("Show Labels", callback=self.toggle_labels),
            rumps.MenuItem("Camera Grant Access", callback=self.grant_camera),
            self._notifications_menu,
            self._sensitivity_menu,
            self._privacy_menu,
            self._break_timer_menu,
            self._gestures_menu,
            rumps.MenuItem("Pause", callback=self.toggle_pause),
            None,
            self._license_menu,
            self._bmc_menu,
            None,
            self._version_item,
            rumps.MenuItem("Quit", callback=self.quit_app),
        ]
        self._detected_item = self.menu["Detected: …"]
        self._pause_item = self.menu["Pause"]
        self._emojis_item = self.menu["Show Emojis"]
        self._labels_item = self.menu["Show Labels"]
        self._camera_item = self.menu["Camera Grant Access"]
        self._quit_item = self.menu["Quit"]
        # Give each actionable menu option a monochrome SF Symbol icon.
        set_symbol_icon(self._detected_item, "magnifyingglass")
        set_symbol_icon(self._stats_menu, "lightbulb")
        set_symbol_icon(self._stats_since_item, "clock")
        set_symbol_icon(self._stats_range_item, "calendar")
        set_symbol_icon(self._stats_live_item, "clock.arrow.circlepath")
        set_symbol_icon(self._stats_activity_header_item, "chart.bar.xaxis")
        set_symbol_icon(self._stats_heatmap_header_item, "square.grid.3x3.fill")
        set_symbol_icon(self._stats_emotions_header_item, "chart.bar")
        set_symbol_icon(self._stats_total_item, "sum")
        # Transparent spacers so the imageless table/chart rows align in the
        # image gutter with the emoji/symbol rows.
        set_spacer_icon(self._stats_header_item)
        set_emoji_icon(self._stats_activity_item, "⏳")
        set_spacer_icon(self._stats_activity_axis_item)
        set_spacer_icon(self._stats_heatmap_axis_item)
        set_symbol_icon(self._stats_export_item, "square.and.arrow.down")
        set_symbol_icon(self._stats_reset_item, "trash")
        set_symbol_icon(self._emojis_item, "face.smiling")
        set_symbol_icon(self._labels_item, "textformat")
        set_symbol_icon(self._camera_item, "camera")
        set_symbol_icon(self._notifications_menu, "bell")
        set_symbol_icon(self._sensitivity_menu, "slider.horizontal.3")
        set_symbol_icon(self._privacy_menu, "lock.shield")
        set_symbol_icon(self._gestures_menu, "face.dashed")
        self._update_break_timer_menu()
        set_symbol_icon(self._ai_provider_menu, "sparkles")
        set_symbol_icon(self._mood_tip_menu, "text.bubble")
        set_symbol_icon(self._pause_item, PAUSE_SYMBOL)
        set_symbol_icon(self._bmc_menu, "cup.and.saucer.fill")
        set_symbol_icon(self._bmc_open_item, "globe")
        set_symbol_icon(self._license_menu, "key.fill")
        set_symbol_icon(self._license_buy_item, "cart")
        set_symbol_icon(self._license_restore_item, "arrow.clockwise")
        set_symbol_icon(self._license_activate_item, "checkmark.seal")
        set_symbol_icon(self._license_deactivate_item, "xmark.seal")
        set_symbol_icon(self._quit_item, "power")
        # Reflect the restored display options in the menu items' checkmarks.
        self._emojis_item.state = self._show_emojis
        self._labels_item.state = self._show_labels
        self._stats_live_item.state = self._stats_live_24h
        # Lock the manual Range control when the live last-24-hours toggle is on.
        if self._stats_live_24h:
            self._set_default_range()
        self._apply_range_lock()
        self._recompute_range_stats()
        self._update_stats_menu()
        self._apply_license_visibility()

        self._worker.start()
        # If a license is stored, confirm it is still active in the background
        # and fall back to the unlicensed UI if Lemon Squeezy says otherwise.
        if self._license_active:
            threading.Thread(target=self._recheck_license, daemon=True).start()

    def _set_menubar(self, icon_path: str | None, title: str | None) -> None:
        """Apply an icon and/or title to the menu bar, skipping no-op updates.

        Setting the new value(s) before clearing the other avoids a momentary
        empty state where rumps falls back to showing the app name. Repeated
        identical renders are skipped so the status item does not flicker.
        """
        display_title = title
        if self._break_timer["duration_seconds"]:
            display_title = (
                f"{title} {BREAK_TIMER_STATUS_SYMBOL}"
                if title
                else BREAK_TIMER_STATUS_SYMBOL
            )
        if (icon_path, display_title) == self._last_render:
            return
        self._last_render = (icon_path, display_title)
        if icon_path is not None:
            self.icon = icon_path
            self.title = display_title
        else:
            self.title = display_title
            self.icon = None

    def open_about_window(self, _sender) -> None:
        """Show Moodito's version, author, and product description."""
        try:
            from AppKit import NSAlert, NSApp, NSImage

            view, _text_view = self._build_about_accessory()
            alert = NSAlert.alloc().init()
            alert.setMessageText_("Moodito")
            alert.setInformativeText_(
                f"Version {app_version()}\nAuthor: {APP_AUTHOR}"
            )
            alert.addButtonWithTitle_("Close")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            alert.runModal()
        except Exception:  # noqa: BLE001 - never let an About UI glitch crash
            pass

    def _build_about_accessory(self):
        """Build the selectable, richly formatted About description view."""
        from AppKit import (
            NSColor,
            NSFont,
            NSFontAttributeName,
            NSForegroundColorAttributeName,
            NSMutableParagraphStyle,
            NSNoBorder,
            NSParagraphStyleAttributeName,
            NSScrollView,
            NSTextView,
            NSView,
            NSViewWidthSizable,
        )
        from Foundation import NSMutableAttributedString, NSMakeRange, NSMakeRect
        from Foundation import NSMakeSize

        width = 470.0
        height = 190.0
        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))
        scroll = NSScrollView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, width, height)
        )
        scroll.setBorderType_(NSNoBorder)
        scroll.setHasVerticalScroller_(True)
        scroll.setAutohidesScrollers_(True)

        paragraph = NSMutableParagraphStyle.alloc().init()
        paragraph.setLineSpacing_(3.0)
        paragraph.setParagraphSpacing_(7.0)
        attributed = NSMutableAttributedString.alloc().initWithString_attributes_(
            ABOUT_DESCRIPTION,
            {
                NSFontAttributeName: NSFont.systemFontOfSize_(13.0),
                NSForegroundColorAttributeName: NSColor.labelColor(),
                NSParagraphStyleAttributeName: paragraph,
            },
        )
        bold_font = NSFont.boldSystemFontOfSize_(13.0)
        for phrase in ABOUT_BOLD_PHRASES:
            start = ABOUT_DESCRIPTION.find(phrase)
            if start >= 0:
                attributed.addAttribute_value_range_(
                    NSFontAttributeName,
                    bold_font,
                    NSMakeRange(start, len(phrase)),
                )

        text_view = NSTextView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, width, height)
        )
        text_view.setEditable_(False)
        text_view.setSelectable_(True)
        text_view.setDrawsBackground_(False)
        text_view.setHorizontallyResizable_(False)
        text_view.setVerticallyResizable_(True)
        text_view.setAutoresizingMask_(NSViewWidthSizable)
        text_view.setTextContainerInset_(NSMakeSize(8.0, 8.0))
        text_view.textContainer().setContainerSize_(NSMakeSize(width - 16.0, 1.0e7))
        text_view.textContainer().setWidthTracksTextView_(True)
        text_view.textStorage().setAttributedString_(attributed)
        text_view.sizeToFit()
        scroll.setDocumentView_(text_view)
        view.addSubview_(scroll)
        return view, text_view

    def _render_emotion(self, result: EmotionResult) -> None:
        """Render an emotion in the menu bar per the show emojis/labels options.

        With emojis off, the Moodito icon replaces the emoji glyph; labels add
        the emotion name. If both options are off, only the Moodito icon shows.
        """
        if self._show_emojis:
            title = (
                result.title if self._show_labels else result.emoji
            )
            self._set_menubar(None, title)
        else:
            label = result.display_label if self._show_labels else None
            self._set_menubar(self._icon_path, label)

    @rumps.timer(UI_REFRESH_INTERVAL)
    def refresh(self, _timer) -> None:
        # Hide the grant-access item once camera permission is authorized.
        self._camera_item.hidden = camera_authorization_status() == 3

        # Apply any license state change made by a background license thread.
        self._consume_license_updates()

        gesture_events = self._worker.consume_gesture_events()

        if self._paused:
            self._reset_privacy()
            self._pause_break_timer()
            self._accumulate_stats("paused")
            return

        error = self._worker.error
        if error:
            self._reset_privacy()
            self._pause_break_timer()
            self._set_menubar(None, "⚠️ Moodito")
            self._detected_item.title = f"Detected: error ({error})"
            self._accumulate_stats("error")
            return

        for gesture in gesture_events:
            if (
                self._gestures.get(gesture, False)
                and not perform_gesture_action(gesture)
                and gesture in SYSTEM_EVENT_GESTURES
                and not self._gesture_accessibility_requested
            ):
                self._gesture_accessibility_requested = True
                request_accessibility_access()

        result = self._worker.result
        face_present = result.label != NO_FACE_LABEL
        self._update_privacy(result.label)
        self._update_break_timer(face_present)
        if self._worker.ready:
            self._notify_emotion_transition(result.label, result.face_count)
        self._render_emotion(result)
        self._detected_item.title = (
            f"Detected: {result.display_label}"
            if result.face_count > 1
            else f"Detected: {result.label} ({result.score:.0%})"
        )
        self._accumulate_stats(result.label, result.score)

    def _flush_raw_buffer(self) -> bool:
        """Persist pending raw samples and clear them only after success."""
        if not append_raw_samples(self._raw_buffer):
            return False
        self._raw_buffer.clear()
        return True

    def _accumulate_stats(self, label: str, score: float | None = None) -> None:
        """Add elapsed time to the current emotion and persist periodically."""
        # Record the raw per-sample reading for the raw data export.
        now = datetime.now()
        timestamp = now.isoformat(timespec="milliseconds")
        self._raw_buffer.append(
            (timestamp, label, "" if score is None else f"{score:.4f}")
        )
        if label in self._stats:
            self._stats[label]["seconds"] += UI_REFRESH_INTERVAL
            # Count a new occurrence each time the emotion changes.
            if label != self._last_emotion:
                self._stats[label]["count"] += 1
        self._last_emotion = label
        # Keep the displayed range stats current without re-reading the raw log
        # every tick. When the live last-24-hours toggle is on, pin the window
        # to the last 24 hours; otherwise only a live ("now") window updates.
        if self._stats_live_24h:
            self._set_default_range()
            self._add_to_range_stats(label)
            self._hourly_activity[now.hour] += UI_REFRESH_INTERVAL
            if label in self._hourly_emotion:
                self._hourly_emotion[label][now.hour] += UI_REFRESH_INTERVAL
        elif self._stats_range_end is None and now >= self._stats_range_start:
            self._add_to_range_stats(label)
            self._hourly_activity[now.hour] += UI_REFRESH_INTERVAL
            if label in self._hourly_emotion:
                self._hourly_emotion[label][now.hour] += UI_REFRESH_INTERVAL
        self._update_stats_menu()

        # Flush to disk roughly every 10 seconds to limit write frequency.
        self._ticks_since_save += 1
        if self._ticks_since_save * UI_REFRESH_INTERVAL >= 10:
            self._ticks_since_save = 0
            save_stats(self._stats, self._stats_started_at)
            self._flush_raw_buffer()
            if self._stats_live_24h:
                # Re-aggregate so samples older than 24h drop out of the window.
                self._recompute_range_stats()

    def _add_to_range_stats(self, label: str) -> None:
        """Add one sample tick to the range stats, counting state changes."""
        if label not in self._range_stats:
            self._range_last_state = label
            return
        self._range_stats[label]["seconds"] += UI_REFRESH_INTERVAL
        if label != self._range_last_state:
            self._range_stats[label]["count"] += 1
        self._range_last_state = label

    def _iter_raw_states(self):
        """Yield (timestamp, state) pairs from the raw log and pending buffer."""
        try:
            with open(RAW_PATH, newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                next(reader, None)  # skip the header row
                for row in reader:
                    if len(row) < 2:
                        continue
                    ts = parse_iso_datetime(row[0])
                    if ts is not None:
                        yield ts, row[1]
        except OSError:
            pass
        for row in self._raw_buffer:
            ts = parse_iso_datetime(row[0])
            if ts is not None:
                yield ts, row[1]

    def _recompute_range_stats(self) -> None:
        """Aggregate the raw log over the selected range into ``_range_stats``."""
        start = self._stats_range_start
        end = self._stats_range_end if self._stats_range_end is not None else datetime.now()
        stats = {key: {"seconds": 0.0, "count": 0} for key in STAT_KEYS}
        hourly = [0.0] * 24
        heat = {key: [0.0] * 24 for key in STAT_KEYS}
        previous: str | None = None
        for ts, state in self._iter_raw_states():
            if ts < start or ts > end:
                continue
            # Count every sample as app-usage time for the hourly activity chart.
            hourly[ts.hour] += UI_REFRESH_INTERVAL
            if state in stats:
                stats[state]["seconds"] += UI_REFRESH_INTERVAL
                heat[state][ts.hour] += UI_REFRESH_INTERVAL
                if state != previous:
                    stats[state]["count"] += 1
            previous = state
        self._range_stats = stats
        self._hourly_activity = hourly
        self._hourly_emotion = heat
        self._range_last_state = previous

    def _set_default_range(self) -> None:
        """Reset the statistics window to the last 24 hours (live, ending now)."""
        now = datetime.now()
        tracking_start = parse_iso_datetime(self._stats_started_at) or now
        start = now - timedelta(hours=24)
        if start < tracking_start:
            start = tracking_start
        self._stats_range_start = start
        self._stats_range_end = None

    def _notify_data_range_changed(self) -> None:
        """Notify with the currently applied Insights date range."""
        end_text = (
            "Now"
            if self._stats_range_end is None
            else format_datetime(self._stats_range_end)
        )
        self._send_notification(
            "data_range_changed",
            f"{format_datetime(self._stats_range_start)} to {end_text}",
        )


    def _update_stats_menu(self) -> None:
        """Refresh the Statistics submenu rows as an aligned table."""
        # Emojis live in the menu image gutter (set once at build time), so the
        # titles are plain monospaced text and every row's columns line up.
        header = (
            f"{'Emotion':<9}"
            f"{'%':>5}"
            f"{'Time':>9}"
            f"{'Count':>7}"
        )
        set_monospaced_title(self._stats_header_item, header)
        total = sum(entry["seconds"] for entry in self._range_stats.values())
        total_count = sum(entry["count"] for entry in self._range_stats.values())
        for key, item in self._stats_items.items():
            entry = self._range_stats[key]
            pct = (entry["seconds"] / total * 100.0) if total else 0.0
            # Fixed-width columns: name | percent | duration | count.
            row = (
                f"{key:<9}"
                f"{pct:>4.0f}%"
                f"{format_duration(entry['seconds']):>9}"
                f"{'×' + str(entry['count']):>7}"
            )
            set_monospaced_title(item, row)
        # Totals row (Σ shown as the item's icon), same columns as above.
        total_row = (
            f"{'Total':<9}"
            f"{100 if total else 0:>4.0f}%"
            f"{format_duration(total):>9}"
            f"{'×' + str(total_count):>7}"
        )
        set_monospaced_title(self._stats_total_item, total_row)
        # "Since" shows when data collection began (not the range start),
        # alongside the raw data size.
        self._stats_since_item.title = (
            f"Since {format_timestamp(self._stats_started_at)}"
            f" · {format_bytes(raw_file_size())}"
        )
        end_text = (
            "Now"
            if self._stats_range_end is None
            else format_datetime(self._stats_range_end)
        )
        self._stats_range_item.title = (
            f"Range: {format_datetime(self._stats_range_start)} → {end_text}"
        )
        self._stats_reset_item.title = "Erase"
        self._update_activity_chart()
        self._update_emotion_heatmap()

    def _update_activity_chart(self) -> None:
        """Refresh the hourly activity sparkline and axis labels."""
        peak = max(self._hourly_activity) if self._hourly_activity else 0.0
        self._stats_activity_header_item.title = (
            f"Activity · busiest hour {format_duration(peak)}"
        )
        set_monospaced_title(
            self._stats_activity_item,
            render_activity_sparkline(self._hourly_activity),
        )
        set_monospaced_title(self._stats_activity_axis_item, ACTIVITY_AXIS)

    def _update_emotion_heatmap(self) -> None:
        """Refresh the emotion×hour heatmap rows and axis labels."""
        strips = render_emotion_heatmap(self._hourly_emotion, STAT_KEYS)
        # Emojis are the rows' icons (set at build time), so the strips are
        # plain monospaced titles that all start at the same gutter x.
        for key, strip in zip(STAT_KEYS, strips):
            set_monospaced_title(self._stats_heatmap_items[key], strip)
        set_monospaced_title(self._stats_heatmap_axis_item, ACTIVITY_AXIS)


    def set_stats_range(self, _sender) -> None:
        """Prompt for the statistics date/time range and apply it.

        The start cannot be earlier than the "Since" (tracking) start, the end
        cannot be later than now, and the start must be strictly before the end;
        an end of 'now' keeps the window live.
        """
        # The range is locked while the live last-24-hours window is on.
        if self._stats_live_24h:
            return
        previous_range = (self._stats_range_start, self._stats_range_end)
        now = datetime.now()
        tracking_start = parse_iso_datetime(self._stats_started_at) or now
        # Pre-fill the prompt with the last applied range so the user's
        # previously entered datetimes are kept.
        start = self._stats_range_start
        end_text = (
            "now"
            if self._stats_range_end is None
            else self._stats_range_end.strftime("%Y-%m-%d %H:%M")
        )
        window = rumps.Window(
            title=STATS_RANGE_TITLE,
            message=(
                "Datetime format YYYY-MM-DD HH:MM\n\n"
                "Use 'begin' as the start for the Since datetime, "
                "and 'now' as the end for a live window."
            ),
            default_text=f"{start.strftime('%Y-%m-%d %H:%M')} to {end_text}",
            ok="Apply",
            cancel="Cancel",
            dimensions=(260, 24),
        )
        response = window.run()
        if not response.clicked:
            return
        parsed = parse_datetime_range(response.text)
        if parsed is None:
            rumps.alert(
                STATS_RANGE_TITLE,
                "Could not understand that range.\n"
                "Use the format START to END (YYYY-MM-DD HH:MM).",
            )
            return
        start_val, end_val = parsed
        # A 'begin' start resolves to the "Since" (data start) datetime.
        if start_val is None:
            start_val = tracking_start
        # The start cannot be before the "Since" (tracking) start.
        start_val = max(start_val, tracking_start)
        if end_val is not None:
            # The end cannot be after now.
            end_val = min(end_val, now)
        # The start cannot equal or come after the end. A live end ("now")
        # is treated as the current time for this comparison.
        effective_end = end_val if end_val is not None else now
        if start_val >= effective_end:
            rumps.alert(
                STATS_RANGE_TITLE,
                "The start must be before the end.",
            )
            return
        self._stats_range_start = start_val
        self._stats_range_end = end_val
        self._recompute_range_stats()
        self._update_stats_menu()
        if previous_range != (self._stats_range_start, self._stats_range_end):
            self._notify_data_range_changed()

    def toggle_live_24h(self, sender) -> None:
        """Toggle the live last-24-hours window on or off.

        When on, the range is pinned to a sliding last-24-hours window and the
        manual Range control is locked. When off, the Range becomes editable
        and keeps whatever window was last shown. Turning it off (to use a
        custom range) requires an active license.
        """
        # Turning the live window off unlocks custom date ranges — a licensed
        # feature. Block it while unlicensed and keep the option checked.
        if self._stats_live_24h and not self._license_active:
            sender.state = True
            rumps.alert(
                LICENSE_ALERT_TITLE,
                "Custom date ranges are a licensed feature.\n\n"
                "Activate a license to turn off “Last 24 Hours” and choose "
                "your own range.",
            )
            return
        self._stats_live_24h = not self._stats_live_24h
        sender.state = self._stats_live_24h
        if self._stats_live_24h:
            self._set_default_range()
        self._apply_range_lock()
        self._recompute_range_stats()
        self._update_stats_menu()
        self._notify_data_range_changed()

    def _apply_range_lock(self) -> None:
        """Enable or disable the manual Range control based on the live toggle."""
        self._stats_range_item.set_callback(
            None if self._stats_live_24h else self.set_stats_range
        )

    def toggle_emojis(self, sender) -> None:
        self._show_emojis = not self._show_emojis
        sender.state = self._show_emojis
        # Persist the choice so it is restored on the next launch.
        self._settings["show_emojis"] = self._show_emojis
        save_settings(self._settings)
        # Apply immediately rather than waiting for the next refresh tick.
        if not self._paused:
            self.refresh(None)

    def toggle_labels(self, sender) -> None:
        self._show_labels = not self._show_labels
        sender.state = self._show_labels
        # Persist the choice so it is restored on the next launch.
        self._settings["show_labels"] = self._show_labels
        save_settings(self._settings)
        # Apply immediately rather than waiting for the next refresh tick.
        if not self._paused:
            self.refresh(None)

    def _load_notifications(self) -> dict[str, bool]:
        """Return validated notification preferences from settings."""
        notifications = dict(DEFAULT_NOTIFICATIONS)
        stored = self._settings.get("notifications")
        if isinstance(stored, dict):
            for key in NOTIFICATION_KEYS:
                if isinstance(stored.get(key), bool):
                    notifications[key] = stored[key]
        return notifications

    def _apply_notifications(self, notifications: dict) -> bool:
        """Validate, apply, and persist all notification toggles."""
        if not all(
            isinstance(notifications.get(key), bool) for key in NOTIFICATION_KEYS
        ):
            return False
        updated = {key: notifications[key] for key in NOTIFICATION_KEYS}
        if updated == self._notifications:
            return True
        self._notifications = updated
        self._settings["notifications"] = dict(updated)
        save_settings(self._settings)
        return True

    def _send_notification(self, event: str, message: str | None = None) -> None:
        """Show an enabled event notification, best-effort."""
        if not self._notifications.get(event, False):
            return
        title, subtitle, default_message = NOTIFICATION_MESSAGES[event]
        notification_message = message or default_message
        self._deliver_notification(event, title, subtitle, notification_message)

    @staticmethod
    def _deliver_notification(
        event: str, title: str, subtitle: str, message: str
    ) -> None:
        """Deliver a notification carrying Show-action occurrence metadata."""
        try:
            rumps.notification(
                title,
                subtitle,
                message,
                data={
                    "event": event,
                    "title": title,
                    "subtitle": subtitle,
                    "message": message,
                    "occurred_at": datetime.now().isoformat(timespec="seconds"),
                },
                action_button="Show",
            )
        except Exception:  # noqa: BLE001 - notifications must not break tracking
            pass

    @staticmethod
    def _notification_detail_values(notification) -> tuple[str, str, datetime | None]:
        """Extract display text and occurrence time from a clicked notification."""
        data = getattr(notification, "data", None)
        data = data if isinstance(data, dict) else {}
        subtitle = str(
            data.get("subtitle") or getattr(notification, "subtitle", "Notification")
        )
        message = str(data.get("message") or getattr(notification, "message", ""))
        occurred_at = parse_iso_datetime(data.get("occurred_at"))
        if occurred_at is None:
            delivered_at = getattr(notification, "delivered_at", None)
            if isinstance(delivered_at, datetime):
                occurred_at = delivered_at
        return subtitle, message, occurred_at

    def _show_notification_details(self, notification) -> None:
        """Show when a clicked notification originally occurred."""
        subtitle, message, occurred_at = self._notification_detail_values(notification)
        occurred_text = (
            occurred_at.strftime("%b %d, %Y at %H:%M:%S")
            if occurred_at is not None
            else "Unknown"
        )
        try:
            from AppKit import NSAlert, NSApp, NSImage

            alert = NSAlert.alloc().init()
            alert.setMessageText_(subtitle)
            alert.setInformativeText_(f"{message}\n\nOccurred\n{occurred_text}")
            alert.addButtonWithTitle_("Close")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            NSApp.activateIgnoringOtherApps_(True)
            alert.runModal()
        except Exception:  # noqa: BLE001 - notification details are best-effort
            pass

    def _send_privacy_notification(
        self, event: str, message: str | None = None
    ) -> None:
        """Compatibility wrapper for Privacy transition notifications."""
        self._send_notification(event, message)

    def _notify_emotion_transition(self, label: str, face_count: int = 1) -> None:
        """Notify once when the detected facial state changes."""
        if label == self._last_notified_emotion:
            return
        self._last_notified_emotion = label
        event = EMOTION_NOTIFICATION_EVENTS.get(label)
        if event is None:
            return
        message = (
            f"{face_count} faces are currently visible."
            if label == MULTI_FACE_LABEL and face_count > 1
            else None
        )
        self._send_notification(event, message)

    def open_notifications_window(self, _sender) -> None:
        """Show the native grouped notification preferences dialog."""
        try:
            from AppKit import NSAlert, NSAlertFirstButtonReturn, NSApp, NSImage

            view, controls = self._build_notifications_accessory()
            alert = NSAlert.alloc().init()
            alert.setMessageText_("Notifications")
            alert.setInformativeText_(
                "Choose which Moodito events can send a macOS notification."
            )
            alert.addButtonWithTitle_("Apply")
            alert.addButtonWithTitle_("Cancel")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            if alert.runModal() == NSAlertFirstButtonReturn:
                self._apply_notifications_from_controls(controls)
        except Exception:  # noqa: BLE001 - never let a UI glitch crash the menu
            pass

    def _apply_notifications_from_controls(self, controls: dict) -> bool:
        """Commit values selected in the Notifications dialog controls."""
        return self._apply_notifications(
            {key: bool(controls[key].state()) for key in NOTIFICATION_KEYS}
        )

    def _build_notifications_accessory(self):
        """Build grouped notification toggles in a fixed-height scroll view."""
        from AppKit import (
            NSButton,
            NSBezelBorder,
            NSControlStateValueOn,
            NSFont,
            NSImage,
            NSImageLeading,
            NSScrollView,
            NSSwitchButton,
            NSTextField,
            NSView,
        )
        from Foundation import NSMakePoint, NSMakeRect

        width = 500.0
        height = 420.0
        toolbar_height = 42.0
        scroll_height = height - toolbar_height
        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))

        summary = NSTextField.alloc().initWithFrame_(
            NSMakeRect(0.0, height - 31.0, 230.0, 22.0)
        )
        summary.setBezeled_(False)
        summary.setDrawsBackground_(False)
        summary.setEditable_(False)
        summary.setSelectable_(False)
        summary.setFont_(NSFont.systemFontOfSize_(12.0))
        view.addSubview_(summary)

        enable_all = NSButton.alloc().initWithFrame_(
            NSMakeRect(280.0, height - 35.0, 100.0, 28.0)
        )
        enable_all.setTitle_("Enable All")
        view.addSubview_(enable_all)
        disable_all = NSButton.alloc().initWithFrame_(
            NSMakeRect(386.0, height - 35.0, 108.0, 28.0)
        )
        disable_all.setTitle_("Disable All")
        view.addSubview_(disable_all)
        for button, symbol_name, tooltip in (
            (enable_all, "checkmark.circle", "Enable every notification"),
            (disable_all, "xmark.circle", "Disable every notification"),
        ):
            image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                symbol_name, button.title()
            )
            if image is not None:
                image.setTemplate_(True)
                button.setImage_(image)
                button.setImagePosition_(NSImageLeading)
            button.setToolTip_(tooltip)

        scroll = NSScrollView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, width, scroll_height)
        )
        scroll.setHasVerticalScroller_(True)
        scroll.setAutohidesScrollers_(True)
        scroll.setBorderType_(NSBezelBorder)
        row_height = 30.0
        group_header_height = 30.0
        group_gap = 8.0
        content_height = sum(
            group_header_height + len(options) * row_height + group_gap
            for _group, options in NOTIFICATION_GROUPS
        )
        document_width = width - 18.0
        document = NSView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, document_width, content_height)
        )
        controls = {}
        cursor = content_height
        for group, options in NOTIFICATION_GROUPS:
            cursor -= group_header_height
            heading = NSTextField.alloc().initWithFrame_(
                NSMakeRect(12.0, cursor + 5.0, document_width - 24.0, 20.0)
            )
            heading.setStringValue_(group.upper())
            heading.setBezeled_(False)
            heading.setDrawsBackground_(False)
            heading.setEditable_(False)
            heading.setSelectable_(False)
            heading.setFont_(NSFont.boldSystemFontOfSize_(11.0))
            document.addSubview_(heading)
            for key, title, symbol_name in options:
                cursor -= row_height
                toggle = NSButton.alloc().initWithFrame_(
                    NSMakeRect(12.0, cursor + 3.0, document_width - 24.0, 24.0)
                )
                toggle.setButtonType_(NSSwitchButton)
                toggle.setTitle_(title)
                image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                    symbol_name, title
                )
                if image is not None:
                    image.setTemplate_(True)
                    toggle.setImage_(image)
                    toggle.setImagePosition_(NSImageLeading)
                toggle.setAllowsMixedState_(False)
                toggle.setState_(
                    NSControlStateValueOn if self._notifications[key] else 0
                )
                toggle.setToolTip_(NOTIFICATION_MESSAGES[key][2])
                document.addSubview_(toggle)
                controls[key] = toggle
            cursor -= group_gap

        handler = _notification_settings_handler_class().alloc().init()
        handler.controls = list(controls.values())
        handler.summary = summary
        for toggle in controls.values():
            toggle.setTarget_(handler)
            toggle.setAction_("toggleChanged:")
        enable_all.setTarget_(handler)
        enable_all.setAction_("enableAll:")
        disable_all.setTarget_(handler)
        disable_all.setAction_("disableAll:")
        handler._update_summary()
        self._notifications_handler = handler

        scroll.setDocumentView_(document)
        document.scrollPoint_(NSMakePoint(0.0, content_height - scroll_height))
        view.addSubview_(scroll)
        return view, controls

    def _load_sensitivity(self) -> dict[str, str]:
        """Return expression and multiple-face settings restored from disk.

        Unknown targets/levels fall back to the default so an edited or stale
        settings file can never break inference.
        """
        stored = self._settings.get("sensitivity")
        result = {
            target: _default_sensitivity(target)
            for target in SENSITIVITY_TARGETS
        }
        if isinstance(stored, dict):
            for target in SENSITIVITY_TARGETS:
                level = stored.get(target)
                if level in _sensitivity_levels(target):
                    result[target] = level
        return result

    def _apply_sensitivity(self, target: str, level: str) -> None:
        """Record a sensitivity option, share it with the worker, and persist.

        Validates inputs so callers (including the settings window) can never
        store a bogus value.
        """
        if level not in _sensitivity_levels(target):
            return
        if self._sensitivity.get(target) == level:
            return
        previous = self._sensitivity.get(target, _default_sensitivity(target))
        self._sensitivity[target] = level
        self._worker.sensitivity = self._sensitivity
        self._settings["sensitivity"] = dict(self._sensitivity)
        save_settings(self._settings)
        self._send_notification(
            "sensitivity_changed",
            f"{_sensitivity_title(target)}: {previous.title()} to {level.title()}",
        )

    def open_sensitivity_window(self, _sender) -> None:
        """Show the Sensitivity dialog (a native NSAlert, like the other windows).

        Built as an NSAlert with a custom accessory view holding segmented
        controls for each expression and multiple-face detection. Changes are
        committed only when Apply is clicked; Cancel discards them.
        """
        try:
            from AppKit import NSAlert, NSAlertFirstButtonReturn, NSApp, NSImage

            view, controls = self._build_sensitivity_accessory()
            alert = NSAlert.alloc().init()
            alert.setMessageText_("Sensitivity")
            alert.setInformativeText_(
                "Adjust expression sensitivity and multiple-face detection."
            )
            alert.addButtonWithTitle_("Apply")
            alert.addButtonWithTitle_("Cancel")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            if alert.runModal() == NSAlertFirstButtonReturn:
                self._apply_sensitivity_from_controls(controls)
        except Exception:  # noqa: BLE001 - never let a UI glitch crash the menu
            pass

    def _apply_sensitivity_from_controls(self, controls: dict) -> None:
        """Commit selected levels and summarize all changes in one alert."""
        changes = []
        for target, control in controls.items():
            levels = _sensitivity_levels(target)
            index = int(control.selectedSegment())
            if 0 <= index < len(levels):
                level = levels[index]
                previous = self._sensitivity.get(
                    target,
                    _default_sensitivity(target),
                )
                if previous != level:
                    self._sensitivity[target] = level
                    changes.append(
                        f"{_sensitivity_title(target)}: "
                        f"{previous.title()} to {level.title()}"
                    )
        if not changes:
            return
        self._worker.sensitivity = self._sensitivity
        self._settings["sensitivity"] = dict(self._sensitivity)
        save_settings(self._settings)
        self._send_notification("sensitivity_changed", "; ".join(changes))

    def _build_sensitivity_accessory(self):
        """Build the expression and multiple-face segmented controls.

        Returns ``(view, {target: NSSegmentedControl})``. Plain frame-based
        layout; each control starts on the target's current option.
        """
        from AppKit import (
            NSFont,
            NSSegmentedControl,
            NSSegmentStyleRounded,
            NSTextField,
            NSView,
        )
        from Foundation import NSMakeRect

        label_w = 120.0
        gap = 10.0
        control_w = 350.0
        segment_w = control_w / len(SENSITIVITY_LEVELS)
        row_h = 34.0
        width = label_w + gap + control_w
        n = len(SENSITIVITY_TARGETS)
        height = n * row_h

        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))
        controls: dict[str, object] = {}
        for i, target in enumerate(SENSITIVITY_TARGETS):
            row_y = height - (i + 1) * row_h
            label = NSTextField.alloc().initWithFrame_(
                NSMakeRect(0.0, row_y + 7.0, label_w, 22.0)
            )
            emoji_key = (
                MULTI_FACE_LABEL
                if target == MULTI_FACE_SENSITIVITY
                else target
            )
            label.setStringValue_(
                f"{EMOTION_EMOJI.get(emoji_key, '')} "
                f"{_sensitivity_title(target)}".strip()
            )
            label.setBezeled_(False)
            label.setDrawsBackground_(False)
            label.setEditable_(False)
            label.setSelectable_(False)
            label.setFont_(NSFont.systemFontOfSize_(13.0))
            view.addSubview_(label)

            levels = _sensitivity_levels(target)
            target_control_w = segment_w * len(levels)
            segmented = NSSegmentedControl.alloc().initWithFrame_(
                NSMakeRect(label_w + gap, row_y + 5.0, target_control_w, 24.0)
            )
            segmented.setSegmentCount_(len(levels))
            segmented.setSegmentStyle_(NSSegmentStyleRounded)
            for seg, level in enumerate(levels):
                segmented.setLabel_forSegment_(level.capitalize(), seg)
                segmented.setWidth_forSegment_(segment_w, seg)
            segmented.setSelectedSegment_(
                levels.index(
                    self._sensitivity.get(
                        target,
                        _default_sensitivity(target),
                    )
                )
            )
            view.addSubview_(segmented)
            controls[target] = segmented

        return view, controls

    @staticmethod
    def _default_privacy_group() -> dict[str, int]:
        """Return disabled defaults for one Privacy trigger."""
        return {
            "microphone_seconds": DEFAULT_PRIVACY_MICROPHONE_SECONDS,
            "speakers_seconds": DEFAULT_PRIVACY_SPEAKERS_SECONDS,
            "screen_brightness_seconds": DEFAULT_PRIVACY_SCREEN_BRIGHTNESS_SECONDS,
            "lock_screen_seconds": DEFAULT_PRIVACY_LOCK_SCREEN_SECONDS,
        }

    def _validated_privacy_group(self, stored: dict) -> dict[str, int]:
        """Overlay valid persisted delays onto one trigger's defaults."""
        group = self._default_privacy_group()
        for key in group:
            value = stored.get(key)
            if self._valid_privacy_delay(value):
                group[key] = value
        return group

    def _migrate_legacy_privacy_group(self, stored: dict) -> dict[str, int] | None:
        """Migrate the oldest shared-delay and channel-toggle settings shape."""
        minutes = stored.get("minutes")
        seconds = stored.get("seconds")
        if not (
            isinstance(minutes, int)
            and not isinstance(minutes, bool)
            and minutes >= 0
            and isinstance(seconds, int)
            and not isinstance(seconds, bool)
            and 0 <= seconds < 60
        ):
            return None
        group = self._default_privacy_group()
        migrated_delay = max(1, min(MAX_PRIVACY_SECONDS, minutes * 60 + seconds))
        for channel in PRIVACY_CHANNELS:
            if stored.get(channel) is True:
                group[f"{channel}_seconds"] = migrated_delay
        return group

    def _load_privacy(self) -> dict:
        """Return per-trigger action delays, migrating older settings shapes."""
        privacy = {
            trigger: self._default_privacy_group() for trigger in PRIVACY_TRIGGERS
        }
        stored = self._settings.get("privacy")
        if not isinstance(stored, dict):
            return privacy

        loaded_group = False
        for trigger in PRIVACY_TRIGGERS:
            group = stored.get(trigger)
            if not isinstance(group, dict):
                continue
            loaded_group = True
            privacy[trigger] = self._validated_privacy_group(group)

        # Versions with one set of four per-action delays used a flat shape.
        # Those settings remain the no-face configuration after upgrading.
        flat_keys = tuple(self._default_privacy_group())
        loaded_flat = any(key in stored for key in flat_keys)
        if not isinstance(stored.get("no_face"), dict) and loaded_flat:
            privacy["no_face"] = self._validated_privacy_group(stored)
        if loaded_group or loaded_flat:
            return privacy

        legacy_group = self._migrate_legacy_privacy_group(stored)
        if legacy_group is not None:
            privacy["no_face"] = legacy_group
        return privacy

    @staticmethod
    def _valid_privacy_delay(value) -> bool:
        """Whether a Privacy delay is between 00:00:00 and 23:59:59."""
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and 0 <= value <= MAX_PRIVACY_SECONDS
        )

    def _apply_privacy(self, privacy: dict) -> bool:
        """Validate, apply, and persist Privacy settings."""
        normalized = {}
        for trigger in PRIVACY_TRIGGERS:
            group = privacy.get(trigger)
            if not isinstance(group, dict):
                return False
            normalized[trigger] = {}
            for action in PRIVACY_ACTIONS:
                key = f"{action}_seconds"
                value = group.get(key)
                if not self._valid_privacy_delay(value):
                    return False
                normalized[trigger][key] = value
        if normalized == self._privacy:
            return True
        if not self._reset_privacy():
            return False
        self._privacy = normalized
        self._settings["privacy"] = {
            trigger: dict(group) for trigger, group in normalized.items()
        }
        save_settings(self._settings)

        action_labels = {
            "microphone": "Microphone",
            "speakers": "Speakers",
            "screen_brightness": "Brightness",
            "lock_screen": "Lock screen",
        }
        summaries = []
        for trigger in PRIVACY_TRIGGERS:
            enabled = [
                f"{action_labels[action]} "
                f"{format_privacy_delay(normalized[trigger][f'{action}_seconds'])}"
                for action in PRIVACY_ACTIONS
                if normalized[trigger][f"{action}_seconds"] > 0
            ]
            summaries.append(
                f"{PRIVACY_TRIGGER_LABELS[trigger]}: "
                f"{', '.join(enabled) if enabled else 'Disabled'}"
            )
        self._send_notification(
            "privacy_settings_changed",
            "; ".join(summaries) + ".",
        )
        return True

    @staticmethod
    def _privacy_trigger_message(trigger: str | None, ended: bool = False) -> str | None:
        """Return notification copy when the multi-face trigger changes."""
        if trigger != "multi_face":
            return None
        return (
            MULTI_FACE_ENDED_NOTIFICATION_MESSAGE
            if ended
            else MULTI_FACE_NOTIFICATION_MESSAGE
        )

    def _send_triggered_privacy_notification(
        self, event: str, trigger: str | None, ended: bool = False
    ) -> None:
        """Send a Privacy event with trigger-specific copy when necessary."""
        message = self._privacy_trigger_message(trigger, ended)
        if message is None:
            self._send_privacy_notification(event)
        else:
            self._send_privacy_notification(event, message)

    def _restore_privacy_audio(self, trigger: str | None = None) -> bool:
        """Restore each channel captured when Privacy activated."""
        restored_all = True
        for channel in PRIVACY_CHANNELS:
            state = self._privacy_audio_states.get(channel)
            if state is None:
                continue
            if not restore_audio_state(state):
                restored_all = False
                continue
            del self._privacy_audio_states[channel]
            changed = channel in self._privacy_changed_channels
            self._privacy_changed_channels.discard(channel)
            if changed:
                event = (
                    "microphone_unmuted" if channel == "microphone" else "speakers_on"
                )
                self._send_triggered_privacy_notification(event, trigger, ended=True)
        return restored_all

    def _reset_privacy(self) -> bool:
        """Cancel trigger timers and restore active Privacy changes."""
        active_trigger = self._privacy_active_trigger
        for trigger in PRIVACY_TRIGGERS:
            self._privacy_trigger_since[trigger] = None
            self._privacy_attempted[trigger].clear()
        audio_restored = self._restore_privacy_audio(active_trigger)
        brightness_restored = self._restore_privacy_screen_brightness(active_trigger)
        restored = audio_restored and brightness_restored
        self._privacy_active_trigger = None if restored else active_trigger
        return restored

    def _restore_privacy_screen_brightness(
        self, trigger: str | None = None
    ) -> bool:
        """Restore every brightness level captured when Privacy dimmed screens."""
        states = self._privacy_brightness_states
        if not states:
            return True
        failed_states = tuple(
            state for state in states if not restore_screen_brightness(state)
        )
        self._privacy_brightness_states = failed_states
        if failed_states:
            return False
        if any(state.level > 0 for state in states):
            self._send_triggered_privacy_notification(
                "brightness_restored", trigger, ended=True
            )
        return True

    @staticmethod
    def _privacy_trigger_for_state(state: str | bool) -> str | None:
        """Map a detected state to a Privacy trigger.

        Boolean support keeps direct callers from the former face-presence API
        compatible while the live app passes detected-state labels.
        """
        if state is False or state == NO_FACE_LABEL:
            return "no_face"
        if state == MULTI_FACE_LABEL:
            return "multi_face"
        return None

    def _update_privacy(self, state: str | bool, now: float | None = None) -> None:
        """Advance Privacy for the current detected state."""
        trigger = self._privacy_trigger_for_state(state)
        if trigger is None or not any(self._privacy[trigger].values()):
            self._reset_privacy()
            return

        if trigger != self._privacy_active_trigger:
            if not self._reset_privacy():
                return
            self._privacy_active_trigger = trigger

        current_time = time.monotonic() if now is None else now
        if self._privacy_trigger_since[trigger] is None:
            self._privacy_trigger_since[trigger] = current_time
        elapsed = current_time - self._privacy_trigger_since[trigger]
        for channel in PRIVACY_CHANNELS:
            self._activate_privacy_channel(trigger, channel, elapsed)
        self._activate_privacy_screen_brightness(trigger, elapsed)
        self._activate_privacy_screen_lock(trigger, elapsed)

    def _activate_privacy_channel(
        self, trigger: str, channel: str, elapsed: float
    ) -> None:
        """Mute one channel once its configured trigger delay has elapsed."""
        delay = self._privacy[trigger][f"{channel}_seconds"]
        if (
            delay == 0
            or elapsed < delay
            or channel in self._privacy_attempted[trigger]
            or channel in self._privacy_audio_states
        ):
            return
        self._privacy_attempted[trigger].add(channel)
        microphone = channel == "microphone"
        result = mute_audio_for_privacy(microphone, not microphone)
        if result is None:
            return
        self._privacy_audio_states[channel] = result.state
        if not result.applied:
            return
        changed = (
            result.state.input_volume not in (None, 0)
            if microphone
            else result.state.output_volume not in (None, 0)
            and result.state.output_muted is False
        )
        if changed:
            self._privacy_changed_channels.add(channel)
            event = "microphone_muted" if microphone else "speakers_off"
            self._send_triggered_privacy_notification(event, trigger)

    def _activate_privacy_screen_brightness(
        self, trigger: str, elapsed: float
    ) -> None:
        """Dim screens once their configured trigger delay has elapsed."""
        action = "screen_brightness"
        delay = self._privacy[trigger][f"{action}_seconds"]
        if (
            delay == 0
            or elapsed < delay
            or action in self._privacy_attempted[trigger]
            or bool(self._privacy_brightness_states)
        ):
            return
        self._privacy_attempted[trigger].add(action)
        states = dim_screens_for_privacy()
        if states:
            self._privacy_brightness_states = states
            if any(state.level > 0 for state in states):
                self._send_triggered_privacy_notification(
                    "brightness_dimmed", trigger
                )

    def _activate_privacy_screen_lock(self, trigger: str, elapsed: float) -> None:
        """Lock the screen once its configured trigger delay has elapsed."""
        action = "lock_screen"
        delay = self._privacy[trigger][f"{action}_seconds"]
        if (
            delay == 0
            or elapsed < delay
            or action in self._privacy_attempted[trigger]
        ):
            return
        if not lock_screen_for_privacy():
            return
        self._privacy_attempted[trigger].add(action)

    def open_privacy_window(self, _sender) -> None:
        """Show the native Privacy delay and channel settings dialog."""
        try:
            from AppKit import NSAlert, NSAlertFirstButtonReturn, NSApp, NSImage

            view, controls = self._build_privacy_accessory()
            alert = NSAlert.alloc().init()
            alert.setMessageText_("Privacy")
            alert.setInformativeText_(
                "Choose a trigger, then set independent action delays. "
                "All zeros disables that action for the selected trigger."
            )
            alert.addButtonWithTitle_("Apply")
            alert.addButtonWithTitle_("Cancel")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            if (
                alert.runModal() == NSAlertFirstButtonReturn
                and not self._apply_privacy_from_controls(controls)
            ):
                rumps.alert(
                    "Privacy",
                    "Use whole numbers: 0-23 hours, 0-59 minutes, and "
                    "0-59 seconds.",
                )
        except Exception:  # noqa: BLE001 - never let a UI glitch crash the menu
            pass

    def _apply_privacy_from_controls(self, controls: dict) -> bool:
        """Commit values selected in the Privacy dialog controls."""
        def total_seconds(trigger: str, action: str) -> int | None:
            prefix = f"{trigger}_{action}"
            hours = int(controls[f"{prefix}_hours"].integerValue())
            minutes = int(controls[f"{prefix}_minutes"].integerValue())
            seconds = int(controls[f"{prefix}_seconds"].integerValue())
            if not (
                0 <= hours <= MAX_PRIVACY_HOURS
                and 0 <= minutes <= MAX_PRIVACY_MINUTES
                and 0 <= seconds <= MAX_PRIVACY_COMPONENT_SECONDS
            ):
                return None
            return hours * 3600 + minutes * 60 + seconds

        privacy = {}
        for trigger in PRIVACY_TRIGGERS:
            privacy[trigger] = {}
            for action in PRIVACY_ACTIONS:
                delay = total_seconds(trigger, action)
                if delay is None:
                    return False
                privacy[trigger][f"{action}_seconds"] = delay
        return self._apply_privacy(privacy)

    def _build_privacy_accessory(self):
        """Build a two-trigger editor with independent H/M/S action counters."""
        from AppKit import (
            NSFont,
            NSImage,
            NSImageView,
            NSSegmentedControl,
            NSSegmentStyleRounded,
            NSStepper,
            NSTextField,
            NSView,
        )
        from Foundation import NSMakeRect, NSNumberFormatter

        width = 480.0
        header_height = 28.0
        row_height = 38.0
        panel_height = header_height + len(PRIVACY_ACTIONS) * row_height
        selector_height = 32.0
        selector_gap = 10.0
        height = panel_height + selector_gap + selector_height
        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))

        def add_label(parent, text: str, x: float, y: float, label_width: float) -> None:
            label = NSTextField.alloc().initWithFrame_(
                NSMakeRect(x, y, label_width, 22.0)
            )
            label.setStringValue_(text)
            label.setBezeled_(False)
            label.setDrawsBackground_(False)
            label.setEditable_(False)
            label.setSelectable_(False)
            label.setFont_(NSFont.systemFontOfSize_(13.0))
            parent.addSubview_(label)

        controls = {}
        fields = []
        steppers = []
        maximums = []
        rows = (
            ("Mute microphone", "microphone", "mic.fill"),
            ("Mute speakers", "speakers", "speaker.wave.2.fill"),
            ("Dim screen", "screen_brightness", "sun.min.fill"),
            ("Lock screen", "lock_screen", "lock.fill"),
        )
        components = (
            ("hours", MAX_PRIVACY_HOURS, 166.0),
            ("minutes", MAX_PRIVACY_MINUTES, 278.0),
            ("seconds", MAX_PRIVACY_COMPONENT_SECONDS, 390.0),
        )
        selector = NSSegmentedControl.alloc().initWithFrame_(
            NSMakeRect(80.0, panel_height + selector_gap, width - 160.0, selector_height)
        )
        selector.setSegmentCount_(len(PRIVACY_TRIGGERS))
        selector.setSegmentStyle_(NSSegmentStyleRounded)
        for index, trigger in enumerate(PRIVACY_TRIGGERS):
            selector.setLabel_forSegment_(PRIVACY_TRIGGER_LABELS[trigger], index)
            selector.setWidth_forSegment_((width - 160.0) / len(PRIVACY_TRIGGERS), index)
        selector.setSelectedSegment_(0)
        view.addSubview_(selector)

        panels = []
        for trigger_index, trigger in enumerate(PRIVACY_TRIGGERS):
            panel = NSView.alloc().initWithFrame_(
                NSMakeRect(0.0, 0.0, width, panel_height)
            )
            panel.setHidden_(trigger_index != 0)
            view.addSubview_(panel)
            panels.append(panel)
            for component, _maximum, x in components:
                add_label(panel, component.capitalize(), x, panel_height - 22.0, 76.0)

            for row_index, (title, action, symbol_name) in enumerate(rows):
                row_y = panel_height - header_height - (row_index + 1) * row_height
                image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                    symbol_name, title
                )
                if image is not None:
                    image.setTemplate_(True)
                    image_view = NSImageView.alloc().initWithFrame_(
                        NSMakeRect(0.0, row_y + 8.0, 18.0, 18.0)
                    )
                    image_view.setImage_(image)
                    panel.addSubview_(image_view)
                add_label(panel, title, 28.0, row_y + 7.0, 128.0)

                duration = self._privacy[trigger][f"{action}_seconds"]
                hours, remainder = divmod(duration, 3600)
                minutes, seconds = divmod(remainder, 60)
                values = {"hours": hours, "minutes": minutes, "seconds": seconds}
                for component, maximum, x in components:
                    tag = len(fields)
                    key = f"{trigger}_{action}_{component}"
                    formatter = NSNumberFormatter.alloc().init()
                    formatter.setAllowsFloats_(False)
                    formatter.setMinimum_(0)
                    formatter.setMaximum_(maximum)
                    field = NSTextField.alloc().initWithFrame_(
                        NSMakeRect(x, row_y + 5.0, 48.0, 24.0)
                    )
                    field.setFormatter_(formatter)
                    field.setIntegerValue_(values[component])
                    field.setTag_(tag)
                    panel.addSubview_(field)

                    stepper = NSStepper.alloc().initWithFrame_(
                        NSMakeRect(x + 52.0, row_y + 3.0, 20.0, 27.0)
                    )
                    stepper.setMinValue_(0.0)
                    stepper.setMaxValue_(float(maximum))
                    stepper.setIncrement_(1.0)
                    stepper.setValueWraps_(False)
                    stepper.setAutorepeat_(True)
                    stepper.setIntegerValue_(values[component])
                    stepper.setTag_(tag)
                    panel.addSubview_(stepper)

                    controls[key] = field
                    controls[f"{key}_stepper"] = stepper
                    fields.append(field)
                    steppers.append(stepper)
                    maximums.append(maximum)

        handler = _bounded_stepper_handler_class().alloc().init()
        handler.fields = fields
        handler.steppers = steppers
        handler.maximums = maximums
        handler.trigger_panels = panels
        for field in fields:
            field.setTarget_(handler)
            field.setAction_("fieldChanged:")
        for stepper in steppers:
            stepper.setTarget_(handler)
            stepper.setAction_("stepperChanged:")
        selector.setTarget_(handler)
        selector.setAction_("triggerChanged:")
        self._privacy_stepper_handler = handler

        controls["_trigger_selector"] = selector
        controls["_trigger_panels"] = panels

        return view, controls

    def _load_gestures(self) -> dict[str, bool]:
        """Return validated face-gesture preferences from settings."""
        gestures = dict(DEFAULT_GESTURES)
        stored = self._settings.get("gestures")
        if isinstance(stored, dict):
            for key in GESTURE_KEYS:
                if isinstance(stored.get(key), bool):
                    gestures[key] = stored[key]
        return gestures

    def _load_gesture_require_command(self) -> bool:
        """Return whether gestures require a held Command key."""
        stored = self._settings.get("gesture_require_command")
        return stored if isinstance(stored, bool) else DEFAULT_REQUIRE_COMMAND

    def _apply_gestures(
        self,
        gestures: dict,
        require_command: bool | None = None,
    ) -> bool:
        """Validate, apply, and persist all face-gesture toggles."""
        if not all(isinstance(gestures.get(key), bool) for key in GESTURE_KEYS):
            return False
        if require_command is None:
            require_command = self._gesture_require_command
        if not isinstance(require_command, bool):
            return False
        updated = {key: gestures[key] for key in GESTURE_KEYS}
        if (
            updated != self._gestures
            or require_command != self._gesture_require_command
        ):
            self._gestures = updated
            self._gesture_require_command = require_command
            self._worker.gestures = updated
            self._worker.gesture_require_command = require_command
            self._settings["gestures"] = dict(updated)
            self._settings["gesture_require_command"] = require_command
            save_settings(self._settings)
        if any(updated[key] for key in SYSTEM_EVENT_GESTURES):
            self._gesture_accessibility_requested = True
            request_accessibility_access()
        return True

    def open_gestures_window(self, _sender) -> None:
        """Show face gestures, their actions, and their macOS shortcuts."""
        try:
            from AppKit import NSAlert, NSAlertFirstButtonReturn, NSApp, NSImage

            view, controls = self._build_gestures_accessory()
            alert = NSAlert.alloc().init()
            alert.setMessageText_("Gestures")
            alert.setInformativeText_(
                "Enable face gestures and choose whether they require "
                "the ⌘ Command key."
            )
            alert.addButtonWithTitle_("Apply")
            alert.addButtonWithTitle_("Cancel")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            if alert.runModal() == NSAlertFirstButtonReturn:
                self._apply_gestures_from_controls(controls)
        except Exception:  # noqa: BLE001 - never let a UI glitch crash the menu
            pass

    def _apply_gestures_from_controls(self, controls: dict) -> bool:
        """Commit gesture toggles selected in the Gestures dialog."""
        return self._apply_gestures(
            {key: bool(controls[key].state()) for key in GESTURE_KEYS},
            bool(controls["_require_command"].state()),
        )

    def _build_gestures_accessory(self):
        """Build the Face Gesture, Action, and Shortcut settings table."""
        from AppKit import (
            NSButton,
            NSControlStateValueOn,
            NSFont,
            NSSwitchButton,
            NSTextField,
            NSView,
        )
        from Foundation import NSMakeRect

        width = 620.0
        header_height = 28.0
        row_height = 32.0
        command_height = 38.0
        height = command_height + header_height + len(GESTURE_SPECS) * row_height
        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))

        def add_label(
            text: str,
            x: float,
            y: float,
            label_width: float,
            *,
            bold: bool = False,
            monospaced: bool = False,
        ) -> None:
            label = NSTextField.alloc().initWithFrame_(
                NSMakeRect(x, y, label_width, 22.0)
            )
            label.setStringValue_(text)
            label.setBezeled_(False)
            label.setDrawsBackground_(False)
            label.setEditable_(False)
            label.setSelectable_(False)
            if bold:
                label.setFont_(NSFont.boldSystemFontOfSize_(12.0))
            elif monospaced:
                label.setFont_(NSFont.userFixedPitchFontOfSize_(12.0))
            else:
                label.setFont_(NSFont.systemFontOfSize_(13.0))
            view.addSubview_(label)

        face_x = 0.0
        action_x = 215.0
        shortcut_x = 465.0
        command_toggle = NSButton.alloc().initWithFrame_(
            NSMakeRect(0.0, height - 30.0, width, 24.0)
        )
        command_toggle.setButtonType_(NSSwitchButton)
        command_toggle.setTitle_("Require ⌘ Command key")
        command_toggle.setAllowsMixedState_(False)
        command_toggle.setState_(
            NSControlStateValueOn if self._gesture_require_command else 0
        )
        command_toggle.setToolTip_(
            "When disabled, enabled gestures work without holding Command"
        )
        view.addSubview_(command_toggle)

        header_y = height - command_height - 22.0
        add_label("Face Gesture", face_x, header_y, 200.0, bold=True)
        add_label("Action", action_x, header_y, 235.0, bold=True)
        add_label("Shortcut", shortcut_x, header_y, 155.0, bold=True)

        controls = {"_require_command": command_toggle}
        for row_index, spec in enumerate(GESTURE_SPECS):
            row_y = (
                height
                - command_height
                - header_height
                - (row_index + 1) * row_height
            )
            toggle = NSButton.alloc().initWithFrame_(
                NSMakeRect(face_x, row_y + 4.0, 205.0, 24.0)
            )
            toggle.setButtonType_(NSSwitchButton)
            toggle.setTitle_(spec.face_gesture)
            toggle.setAllowsMixedState_(False)
            toggle.setState_(
                NSControlStateValueOn if self._gestures[spec.key] else 0
            )
            toggle.setToolTip_(f"Enable {spec.face_gesture}")
            view.addSubview_(toggle)
            controls[spec.key] = toggle
            add_label(spec.action, action_x, row_y + 5.0, 235.0)
            add_label(
                spec.shortcut,
                shortcut_x,
                row_y + 5.0,
                155.0,
                monospaced=True,
            )

        return view, controls

    def _load_break_timer(self) -> dict:
        """Load the persisted recurring Break Timer configuration."""
        timer = {
            "duration_seconds": DEFAULT_BREAK_TIMER_SECONDS,
            "absence_reset_percent": DEFAULT_BREAK_TIMER_RESET_PERCENT,
            "fired": False,
        }
        stored = self._settings.get("break_timer")
        if not isinstance(stored, dict):
            return timer
        duration = stored.get("duration_seconds")
        reset_percent = stored.get("absence_reset_percent")
        if self._valid_privacy_delay(duration):
            timer["duration_seconds"] = duration
        if (
            isinstance(reset_percent, int)
            and not isinstance(reset_percent, bool)
            and 0 <= reset_percent <= MAX_BREAK_TIMER_RESET_PERCENT
        ):
            timer["absence_reset_percent"] = reset_percent
        # Older versions persisted a terminal fired state. Timers are recurring
        # now, so any configured timer starts a fresh countdown after launch.
        timer["fired"] = False
        return timer

    def open_break_timer_window(self, _sender) -> None:
        """Show the native Break Timer duration and reset settings dialog."""
        try:
            from AppKit import NSAlert, NSAlertFirstButtonReturn, NSApp, NSImage

            view, controls = self._build_break_timer_accessory()
            alert = NSAlert.alloc().init()
            alert.setMessageText_(BREAK_TIMER_LABEL)
            alert.setInformativeText_(
                "Set a recurring countdown. A continuous no-face period longer "
                "than the reset percentage restarts it when your face returns. "
                "Set the duration to all zeros to disable."
            )
            alert.addButtonWithTitle_("Apply")
            alert.addButtonWithTitle_("Cancel")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            if (
                alert.runModal() == NSAlertFirstButtonReturn
                and not self._apply_break_timer_from_controls(controls)
            ):
                rumps.alert(
                    BREAK_TIMER_LABEL,
                    "Use 0-23 hours, 0-59 minutes, 0-59 seconds, and a reset "
                    "percentage from 0 to 99.",
                )
        except Exception:  # noqa: BLE001 - never let a UI glitch crash the menu
            pass

    def _apply_break_timer_from_controls(self, controls: dict) -> bool:
        """Validate and apply the values selected in the Break Timer dialog."""
        hours = int(controls["hours"].integerValue())
        minutes = int(controls["minutes"].integerValue())
        seconds = int(controls["seconds"].integerValue())
        reset_percent = int(controls["reset_percent"].integerValue())
        if not (
            0 <= hours <= MAX_PRIVACY_HOURS
            and 0 <= minutes <= MAX_PRIVACY_MINUTES
            and 0 <= seconds <= MAX_PRIVACY_COMPONENT_SECONDS
        ):
            return False
        return self._apply_break_timer(
            hours * 3600 + minutes * 60 + seconds,
            reset_percent,
        )

    def _build_break_timer_accessory(self):
        """Build H/M/S duration and no-face reset percentage controls."""
        from AppKit import (
            NSFont,
            NSImage,
            NSImageView,
            NSStepper,
            NSTextField,
            NSView,
        )
        from Foundation import NSMakeRect, NSNumberFormatter

        width = 480.0
        height = 104.0
        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))

        def add_label(text: str, x: float, y: float, label_width: float) -> None:
            label = NSTextField.alloc().initWithFrame_(
                NSMakeRect(x, y, label_width, 22.0)
            )
            label.setStringValue_(text)
            label.setBezeled_(False)
            label.setDrawsBackground_(False)
            label.setEditable_(False)
            label.setSelectable_(False)
            label.setFont_(NSFont.systemFontOfSize_(13.0))
            view.addSubview_(label)

        def add_icon(symbol_name: str, description: str, y: float) -> None:
            image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                symbol_name, description
            )
            if image is None:
                return
            image.setTemplate_(True)
            image_view = NSImageView.alloc().initWithFrame_(
                NSMakeRect(0.0, y + 8.0, 18.0, 18.0)
            )
            image_view.setImage_(image)
            view.addSubview_(image_view)

        controls = {}
        fields = []
        steppers = []
        maximums = []

        components = (
            ("hours", MAX_PRIVACY_HOURS, 166.0),
            ("minutes", MAX_PRIVACY_MINUTES, 278.0),
            ("seconds", MAX_PRIVACY_COMPONENT_SECONDS, 390.0),
        )
        for component, _maximum, x in components:
            add_label(component.capitalize(), x, 82.0, 76.0)

        duration = self._break_timer["duration_seconds"]
        hours, remainder = divmod(duration, 3600)
        minutes, seconds = divmod(remainder, 60)
        values = {"hours": hours, "minutes": minutes, "seconds": seconds}
        add_icon("clock", "Countdown duration", 42.0)
        add_label("Countdown", 28.0, 49.0, 128.0)

        def add_counter(key: str, value: int, maximum: int, x: float, y: float):
            tag = len(fields)
            formatter = NSNumberFormatter.alloc().init()
            formatter.setAllowsFloats_(False)
            formatter.setMinimum_(0)
            formatter.setMaximum_(maximum)
            field = NSTextField.alloc().initWithFrame_(
                NSMakeRect(x, y + 5.0, 48.0, 24.0)
            )
            field.setFormatter_(formatter)
            field.setIntegerValue_(value)
            field.setTag_(tag)
            view.addSubview_(field)

            stepper = NSStepper.alloc().initWithFrame_(
                NSMakeRect(x + 52.0, y + 3.0, 20.0, 27.0)
            )
            stepper.setMinValue_(0.0)
            stepper.setMaxValue_(float(maximum))
            stepper.setIncrement_(1.0)
            stepper.setValueWraps_(False)
            stepper.setAutorepeat_(True)
            stepper.setIntegerValue_(value)
            stepper.setTag_(tag)
            view.addSubview_(stepper)

            controls[key] = field
            controls[f"{key}_stepper"] = stepper
            fields.append(field)
            steppers.append(stepper)
            maximums.append(maximum)

        for component, maximum, x in components:
            add_counter(component, values[component], maximum, x, 42.0)

        add_icon("arrow.counterclockwise", "No-face reset threshold", 0.0)
        add_label("Reset after no face", 28.0, 7.0, 128.0)
        add_counter(
            "reset_percent",
            self._break_timer["absence_reset_percent"],
            MAX_BREAK_TIMER_RESET_PERCENT,
            166.0,
            0.0,
        )
        add_label("% of countdown", 244.0, 7.0, 110.0)

        handler = _bounded_stepper_handler_class().alloc().init()
        handler.fields = fields
        handler.steppers = steppers
        handler.maximums = maximums
        for field in fields:
            field.setTarget_(handler)
            field.setAction_("fieldChanged:")
        for stepper in steppers:
            stepper.setTarget_(handler)
            stepper.setAction_("stepperChanged:")
        self._break_timer_stepper_handler = handler
        return view, controls

    def _reset_break_timer_runtime(self, *, start_pending: bool = False) -> None:
        """Reset transient countdown and continuous-absence state."""
        self._break_timer_elapsed = 0.0
        self._break_timer_last_update = None
        self._break_timer_no_face_since = None
        self._break_timer_waiting_for_face = False
        self._break_timer_start_pending = start_pending

    def _apply_break_timer(self, duration_seconds: int, reset_percent: int) -> bool:
        """Validate, persist, and explicitly start a fresh Break Timer."""
        if not self._valid_privacy_delay(duration_seconds) or not (
            isinstance(reset_percent, int)
            and not isinstance(reset_percent, bool)
            and 0 <= reset_percent <= MAX_BREAK_TIMER_RESET_PERCENT
        ):
            return False
        self._break_timer = {
            "duration_seconds": duration_seconds,
            "absence_reset_percent": reset_percent,
            "fired": False,
        }
        self._reset_break_timer_runtime(start_pending=duration_seconds > 0)
        self._settings["break_timer"] = dict(self._break_timer)
        save_settings(self._settings)
        self._update_break_timer_menu()
        self._notify_break_timer_started()
        return True

    def _update_break_timer_menu(self) -> None:
        """Show the permanent clock icon and configured remaining duration."""
        title = BREAK_TIMER_MENU_TITLE
        duration = self._break_timer["duration_seconds"]
        if duration:
            remaining = max(0, math.ceil(duration - self._break_timer_elapsed))
            hours, remainder = divmod(remaining, 3600)
            minutes, seconds = divmod(remainder, 60)
            title = f"{title} [{hours:02d}:{minutes:02d}:{seconds:02d}]"
        self._break_timer_menu.title = title
        set_symbol_icon(self._break_timer_menu, "clock")

    def _update_break_timer(
        self, face_present: bool, now: float | None = None
    ) -> None:
        """Advance the countdown and reset it after a long absence."""
        duration = self._break_timer["duration_seconds"]
        if duration == 0 or self._break_timer["fired"]:
            return
        current_time = time.monotonic() if now is None else now
        if self._break_timer_last_update is None:
            self._break_timer_last_update = current_time
            self._break_timer_no_face_since = None if face_present else current_time
            self._notify_break_timer_started()
            return

        delta = max(0.0, current_time - self._break_timer_last_update)
        self._break_timer_last_update = current_time
        if self._break_timer_waiting_for_face:
            self._resume_break_timer_after_absence(face_present, current_time)
            return

        self._break_timer_elapsed += delta
        if self._reset_break_timer_for_absence(face_present, current_time, duration):
            self._update_break_timer_menu()
            return

        self._update_break_timer_menu()
        if self._break_timer_elapsed >= duration:
            self._finish_break_timer()

    def _resume_break_timer_after_absence(
        self, face_present: bool, current_time: float
    ) -> None:
        """Start a fresh countdown when a face returns after an absence reset."""
        if not face_present:
            return
        self._reset_break_timer_runtime(start_pending=True)
        self._break_timer_last_update = current_time
        self._update_break_timer_menu()
        self._notify_break_timer_started()

    def _reset_break_timer_for_absence(
        self, face_present: bool, current_time: float, duration: int
    ) -> bool:
        """Reset and hold the timer after a qualifying continuous absence."""
        if face_present:
            self._break_timer_no_face_since = None
            return False
        if self._break_timer_no_face_since is None:
            self._break_timer_no_face_since = current_time
        absence = current_time - self._break_timer_no_face_since
        reset_after = duration * self._break_timer["absence_reset_percent"] / 100.0
        if absence <= reset_after:
            return False
        self._break_timer_elapsed = 0.0
        self._break_timer_waiting_for_face = True
        return True

    def _finish_break_timer(self) -> None:
        """Show the reminder, then start a fresh countdown after dismissal."""
        self._break_timer["fired"] = True
        self._send_notification("break_timer_finished")
        try:
            self._show_break_timer_alert()
        finally:
            self._break_timer["fired"] = False
            self._reset_break_timer_runtime(start_pending=True)
            self._settings["break_timer"] = dict(self._break_timer)
            save_settings(self._settings)
            self._update_break_timer_menu()
            self._notify_break_timer_started()

    def _notify_break_timer_started(self) -> None:
        """Send the enabled notification once at the start of each cycle."""
        if not self._break_timer_start_pending:
            return
        self._break_timer_start_pending = False
        duration = format_privacy_delay(self._break_timer["duration_seconds"])
        self._send_notification(
            "break_timer_started",
            f"Next break in {duration}.",
        )

    def _pause_break_timer(self) -> None:
        """Exclude paused/error time from the active countdown."""
        self._break_timer_last_update = None
        if not self._break_timer_waiting_for_face:
            self._break_timer_no_face_since = None

    def _show_break_timer_alert(self) -> None:
        """Tell the user that the configured countdown has finished."""
        try:
            from AppKit import NSAlert, NSApp, NSImage

            alert = NSAlert.alloc().init()
            alert.setMessageText_("Break Time")
            alert.setInformativeText_(
                "Your break timer has finished. It is time to take a break."
            )
            alert.addButtonWithTitle_("OK")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            NSApp.activateIgnoringOtherApps_(True)
            alert.runModal()
        except Exception:  # noqa: BLE001 - never let an alert crash the menu
            pass

    def _load_ai_provider(self) -> dict:
        """Return the AI provider config, restored from settings.

        Shape: ``{"provider": <name>, "providers": {<name>: {<field>: str}}}``.
        Unknown providers/fields are dropped so a stale or hand-edited settings
        file can never break the dialog.
        """
        stored = self._settings.get("ai_provider")
        config: dict = {"provider": DEFAULT_AI_PROVIDER, "providers": {}}
        if isinstance(stored, dict):
            provider = stored.get("provider")
            if provider in AI_PROVIDERS:
                config["provider"] = provider
            providers = stored.get("providers")
            if isinstance(providers, dict):
                for name in AI_PROVIDERS:
                    values = providers.get(name)
                    if isinstance(values, dict):
                        config["providers"][name] = {
                            key: str(values.get(key, ""))
                            for key in AI_PROVIDER_FIELDS[name]
                        }
        return config

    def _ai_provider_values(self, provider: str) -> dict[str, str]:
        """Return the stored field values for ``provider`` (empty if none)."""
        stored = self._ai_provider.get("providers", {}).get(provider, {})
        return {key: str(stored.get(key, "")) for key in AI_PROVIDER_FIELDS.get(provider, ())}

    def _apply_ai_provider(self, provider: str, values: dict[str, str]) -> None:
        """Record the selected provider and its credentials, then persist them.

        Validates the provider so callers can never store a bogus value; only
        the fields that apply to the provider are kept.
        """
        if provider not in AI_PROVIDERS:
            return
        cleaned = {
            key: str(values.get(key, "")).strip() for key in AI_PROVIDER_FIELDS[provider]
        }
        changed = (
            self._ai_provider.get("provider") != provider
            or self._ai_provider.get("providers", {}).get(provider) != cleaned
        )
        self._ai_provider["provider"] = provider
        self._ai_provider.setdefault("providers", {})[provider] = cleaned
        self._settings["ai_provider"] = self._ai_provider
        save_settings(self._settings)
        self._update_ai_provider_menu()
        if changed:
            model = cleaned.get("model", "")
            detail = f"{provider} ({model})" if model else provider
            self._send_notification("ai_provider_changed", f"Now using {detail}.")

    def _update_ai_provider_menu(self) -> None:
        """Reflect the currently selected AI provider (and model) in the title.

        A trailing ✓ marks a provider whose configuration is complete; a
        trailing ✗ marks one that still needs setup.
        """
        provider = self._ai_provider.get("provider", DEFAULT_AI_PROVIDER)
        config = self._ai_provider_values(provider)
        mark = "✗" if ai_provider_config_error(provider, config) else "✓"
        model = config.get("model", "").strip()
        title = f"AI Provider: {provider}"
        if model:
            title += f" ({model})"
        self._ai_provider_menu.title = f"{title} {mark}"

    def open_ai_provider_window(self, _sender) -> None:
        """Show the AI Provider dialog (a native NSAlert, like Sensitivity).

        The user first picks a provider; clicking Continue opens a second dialog
        with exactly the credential fields that provider needs. Cancel discards.
        """
        try:
            from AppKit import NSAlert, NSAlertFirstButtonReturn, NSApp, NSImage

            view, popup = self._build_ai_provider_accessory()
            alert = NSAlert.alloc().init()
            alert.setMessageText_("AI Provider")
            alert.setInformativeText_("Choose which AI service Moodito should use.")
            alert.addButtonWithTitle_("Continue")
            alert.addButtonWithTitle_("Cancel")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            if alert.runModal() == NSAlertFirstButtonReturn:
                index = int(popup.indexOfSelectedItem())
                if 0 <= index < len(AI_PROVIDERS):
                    self._open_ai_provider_fields(AI_PROVIDERS[index])
        except Exception:  # noqa: BLE001 - never let a UI glitch crash the menu
            pass

    def _open_ai_provider_fields(self, provider: str) -> None:
        """Show the credential dialog for ``provider`` and commit on Apply.

        The accessory view's "Connection" row carries a Test button that
        verifies the entered details in place and a Clear button that removes
        any saved credentials for the provider. Clicking Apply re-runs the
        connection test: the provider is committed only if the test succeeds,
        otherwise the failure is shown and the dialog stays open so the user can
        fix the details (or Cancel).
        """
        try:
            from AppKit import NSAlert, NSAlertFirstButtonReturn, NSApp, NSImage

            view, fields, status = self._build_ai_fields_accessory(provider)
            alert = NSAlert.alloc().init()
            alert.setMessageText_(f"{provider} Settings")
            alert.setInformativeText_(
                "Enter the details for this provider. Apply saves them only "
                "after a successful connection test."
            )
            alert.addButtonWithTitle_("Apply")
            alert.addButtonWithTitle_("Cancel")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            while alert.runModal() == NSAlertFirstButtonReturn:
                values = {key: str(field.stringValue()) for key, field in fields.items()}
                if self._apply_ai_provider_if_tested(provider, values, status):
                    return
        except Exception:  # noqa: BLE001 - never let a UI glitch crash the menu
            pass

    def _clear_ai_provider(self, provider: str) -> None:
        """Remove any saved credentials for ``provider`` and persist."""
        providers = self._ai_provider.get("providers", {})
        if provider in providers:
            del providers[provider]
            self._settings["ai_provider"] = self._ai_provider
            save_settings(self._settings)
            self._send_notification(
                "ai_provider_changed", f"Cleared saved {provider} settings."
            )
        self._update_ai_provider_menu()

    def _clear_ai_provider_in_dialog(self, provider: str, fields: dict, status) -> None:
        """Clear the saved credentials and empty the dialog's fields in place."""
        self._clear_ai_provider(provider)
        for field in fields.values():
            field.setStringValue_("")
        status.setStringValue_("🧹 Cleared saved credentials.")
        status.setToolTip_("")

    def _apply_ai_provider_if_tested(
        self, provider: str, values: dict, status
    ) -> bool:
        """Test ``values`` and commit them only if the connection succeeds.

        Updates the ``status`` label with the ✅/❌ result and returns ``True``
        when the provider was applied (test passed), ``False`` otherwise.
        """
        ok, message = test_ai_connection(provider, values)
        status.setStringValue_(("✅ " if ok else "❌ ") + message)
        status.setToolTip_(message)
        if ok:
            self._apply_ai_provider(provider, values)
        return ok

    def _run_ai_connection_test(self, provider: str, fields: dict, status) -> None:
        """Test the credentials currently typed in ``fields`` and show the result.

        Updates the ``status`` label in the dialog in place (✅/❌ + message);
        the full message is also set as its tooltip for long errors.
        """
        values = {key: str(field.stringValue()) for key, field in fields.items()}
        ok, message = test_ai_connection(provider, values)
        status.setStringValue_(("✅ " if ok else "❌ ") + message)
        status.setToolTip_(message)

    def _build_ai_provider_accessory(self):
        """Build the provider-selection accessory view: a labelled pop-up.

        Returns ``(view, NSPopUpButton)``; the pop-up starts on the currently
        selected provider.
        """
        from AppKit import NSFont, NSPopUpButton, NSTextField, NSView
        from Foundation import NSMakeRect

        label_w = 80.0
        gap = 10.0
        control_w = 200.0
        width = label_w + gap + control_w
        height = 32.0

        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))
        label = NSTextField.alloc().initWithFrame_(NSMakeRect(0.0, 5.0, label_w, 22.0))
        label.setStringValue_("Provider")
        label.setBezeled_(False)
        label.setDrawsBackground_(False)
        label.setEditable_(False)
        label.setSelectable_(False)
        label.setFont_(NSFont.systemFontOfSize_(13.0))
        view.addSubview_(label)

        popup = NSPopUpButton.alloc().initWithFrame_pullsDown_(
            NSMakeRect(label_w + gap, 3.0, control_w, 26.0), False
        )
        for name in AI_PROVIDERS:
            popup.addItemWithTitle_(name)
        current = self._ai_provider.get("provider", DEFAULT_AI_PROVIDER)
        if current in AI_PROVIDERS:
            popup.selectItemAtIndex_(AI_PROVIDERS.index(current))
        view.addSubview_(popup)

        return view, popup

    def _build_ai_fields_accessory(self, provider: str):
        """Build the credential accessory view for ``provider``.

        Returns ``(view, {field_key: NSTextField})`` with one labelled text
        field per credential the provider needs (the API key uses a secure
        field), plus a "Connection" row holding a rectangular Test button and a
        status label. Each field starts pre-filled with its stored value.
        """
        from AppKit import (
            NSBezelStyleRounded,
            NSButton,
            NSFont,
            NSLineBreakByWordWrapping,
            NSSecureTextField,
            NSTextField,
            NSView,
        )
        from Foundation import NSMakeRect

        keys = AI_PROVIDER_FIELDS.get(provider, ())
        stored = self._ai_provider_values(provider)
        label_w = 80.0
        gap = 10.0
        field_w = 260.0
        row_h = 30.0
        width = label_w + gap + field_w
        # A row per field, the connection (label + Test button) row, then a
        # multi-line area below it that wraps long status / error messages.
        conn_row_h = row_h
        status_h = 60.0
        height = len(keys) * row_h + conn_row_h + status_h

        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))
        fields: dict[str, object] = {}
        for i, key in enumerate(keys):
            row_y = height - (i + 1) * row_h
            label = NSTextField.alloc().initWithFrame_(
                NSMakeRect(0.0, row_y + 4.0, label_w, 22.0)
            )
            label.setStringValue_(AI_FIELD_LABELS.get(key, key))
            label.setBezeled_(False)
            label.setDrawsBackground_(False)
            label.setEditable_(False)
            label.setSelectable_(False)
            label.setFont_(NSFont.systemFontOfSize_(13.0))
            view.addSubview_(label)

            field_cls = NSSecureTextField if key == "api_key" else NSTextField
            field = field_cls.alloc().initWithFrame_(
                NSMakeRect(label_w + gap, row_y + 2.0, field_w, 24.0)
            )
            field.setStringValue_(stored.get(key, ""))
            field.setPlaceholderString_(AI_FIELD_PLACEHOLDERS.get(key, ""))
            view.addSubview_(field)
            fields[key] = field

        # Connection row: "Connection" label + rectangular Test/Clear buttons.
        conn_y = status_h
        conn_label = NSTextField.alloc().initWithFrame_(
            NSMakeRect(0.0, conn_y + 4.0, label_w, 22.0)
        )
        conn_label.setStringValue_("Connection")
        conn_label.setBezeled_(False)
        conn_label.setDrawsBackground_(False)
        conn_label.setEditable_(False)
        conn_label.setSelectable_(False)
        conn_label.setFont_(NSFont.systemFontOfSize_(13.0))
        view.addSubview_(conn_label)

        button_w = 70.0
        button = NSButton.alloc().initWithFrame_(
            NSMakeRect(label_w + gap, conn_y + 1.0, button_w, 26.0)
        )
        button.setTitle_("Test")
        button.setBezelStyle_(NSBezelStyleRounded)
        view.addSubview_(button)

        # "Clear" button right next to "Test", with the same style.
        clear_button = NSButton.alloc().initWithFrame_(
            NSMakeRect(label_w + gap + button_w + gap, conn_y + 1.0, button_w, 26.0)
        )
        clear_button.setTitle_("Clear")
        clear_button.setBezelStyle_(NSBezelStyleRounded)
        view.addSubview_(clear_button)

        # Full-width multi-line status area so long errors wrap and stay visible.
        status = NSTextField.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, width, status_h)
        )
        status.setStringValue_("")
        status.setBezeled_(False)
        status.setDrawsBackground_(False)
        status.setEditable_(False)
        status.setSelectable_(True)
        status.setFont_(NSFont.systemFontOfSize_(12.0))
        status.setUsesSingleLineMode_(False)
        status.setMaximumNumberOfLines_(0)
        status.cell().setWraps_(True)
        status.cell().setLineBreakMode_(NSLineBreakByWordWrapping)
        view.addSubview_(status)

        # Wire the buttons to a retained ObjC handler (test in place / clear).
        handler = _ai_test_handler_class().alloc().init()
        handler.app = self
        handler.provider = provider
        handler.fields = fields
        handler.status = status
        button.setTarget_(handler)
        button.setAction_("runTest:")
        clear_button.setTarget_(handler)
        clear_button.setAction_("clearProvider:")
        # Keep a strong reference so the handler outlives the modal dialog.
        self._ai_test_handler = handler

        return view, fields, status

    def mood_tip(self, _sender) -> None:
        """Open the Mood Tip window: a fixed-size, scrollable report viewer.

        The window opens immediately; the (potentially slow) LLM report is
        generated only when the user clicks the in-window "Generate Report"
        button. The report area scrolls vertically so the window keeps a
        constant size regardless of how long the report is.
        """
        try:
            from AppKit import NSAlert, NSApp, NSImage

            view = self._build_mood_tip_accessory()
            alert = NSAlert.alloc().init()
            alert.setMessageText_(MOOD_TIP_TITLE)
            alert.setInformativeText_(
                "A wellbeing report for your selected date range. Click "
                "“Generate Report” to ask your AI provider."
            )
            alert.addButtonWithTitle_("Close")
            icon = NSImage.alloc().initByReferencingFile_(resource_path(MENUBAR_ICON))
            if icon is not None and icon.isValid():
                alert.setIcon_(icon)
            alert.setAccessoryView_(view)
            NSApp.activateIgnoringOtherApps_(True)
            alert.runModal()
        except Exception:  # noqa: BLE001 - never let a UI glitch crash the menu
            pass

    def _build_mood_tip_accessory(self):
        """Build the Mood Tip accessory view.

        Returns the ``NSView`` containing an optional activity description input,
        "Generate Report" and "Save as PDF" buttons, and a fixed-size, read-only,
        vertically scrolling text area for the report. The buttons are wired to a
        retained ObjC handler that drives report generation and PDF export.
        """
        from AppKit import (
            NSBezelBorder,
            NSBezelStyleRounded,
            NSButton,
            NSFont,
            NSScrollView,
            NSTextField,
            NSTextView,
            NSView,
            NSViewWidthSizable,
        )
        from Foundation import NSMakeRect, NSMakeSize

        width = 520.0
        text_h = 360.0
        activity_h = 60.0
        label_h = 17.0
        button_h = 28.0
        gap = 10.0
        height = text_h + gap + button_h + gap + activity_h + label_h + gap

        view = NSView.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, width, height))

        # --- Activity description (optional user input) at the top ---
        activity_top = text_h + gap + button_h + gap + activity_h
        label = NSTextField.alloc().initWithFrame_(
            NSMakeRect(0.0, activity_top + 2.0, width, label_h)
        )
        label.setStringValue_(
            "Activity during this period (optional):"
        )
        label.setBezeled_(False)
        label.setDrawsBackground_(False)
        label.setEditable_(False)
        label.setSelectable_(False)
        label.setFont_(NSFont.systemFontOfSize_(12.0))
        view.addSubview_(label)

        activity_scroll = NSScrollView.alloc().initWithFrame_(
            NSMakeRect(0.0, text_h + gap + button_h + gap, width, activity_h)
        )
        activity_scroll.setHasVerticalScroller_(True)
        activity_scroll.setHasHorizontalScroller_(False)
        activity_scroll.setAutohidesScrollers_(True)
        activity_scroll.setBorderType_(NSBezelBorder)

        activity_view = NSTextView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, width, activity_h)
        )
        activity_view.setEditable_(True)
        activity_view.setSelectable_(True)
        activity_view.setRichText_(False)
        activity_view.setVerticallyResizable_(True)
        activity_view.setHorizontallyResizable_(False)
        activity_view.setMinSize_(NSMakeSize(0.0, activity_h))
        activity_view.setMaxSize_(NSMakeSize(1.0e7, 1.0e7))
        activity_view.setAutoresizingMask_(NSViewWidthSizable)
        activity_view.setTextContainerInset_(NSMakeSize(6.0, 4.0))
        activity_view.textContainer().setWidthTracksTextView_(True)
        activity_view.setFont_(NSFont.systemFontOfSize_(13.0))
        activity_scroll.setDocumentView_(activity_view)
        view.addSubview_(activity_scroll)

        # --- Buttons row ---
        button_y = text_h + gap

        # "Generate Report" button.
        button = NSButton.alloc().initWithFrame_(
            NSMakeRect(0.0, button_y, 160.0, button_h)
        )
        button.setTitle_("Generate Report")
        button.setBezelStyle_(NSBezelStyleRounded)
        view.addSubview_(button)

        # "Save as PDF" button, disabled until a report has been generated.
        pdf_button = NSButton.alloc().initWithFrame_(
            NSMakeRect(width - 130.0, button_y, 130.0, button_h)
        )
        pdf_button.setTitle_("Save as PDF")
        pdf_button.setBezelStyle_(NSBezelStyleRounded)
        pdf_button.setEnabled_(False)
        view.addSubview_(pdf_button)

        # --- Fixed-size, vertically scrolling, read-only report area ---
        scroll = NSScrollView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, width, text_h)
        )
        scroll.setHasVerticalScroller_(True)
        scroll.setHasHorizontalScroller_(False)
        scroll.setAutohidesScrollers_(True)
        scroll.setBorderType_(NSBezelBorder)

        text_view = NSTextView.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, width, text_h)
        )
        text_view.setEditable_(False)
        text_view.setSelectable_(True)
        text_view.setRichText_(False)
        text_view.setVerticallyResizable_(True)
        text_view.setHorizontallyResizable_(False)
        text_view.setMinSize_(NSMakeSize(0.0, text_h))
        text_view.setMaxSize_(NSMakeSize(1.0e7, 1.0e7))
        text_view.setAutoresizingMask_(NSViewWidthSizable)
        text_view.setTextContainerInset_(NSMakeSize(6.0, 8.0))
        text_view.textContainer().setWidthTracksTextView_(True)
        text_view.setString_(MOOD_TIP_INTRO)
        scroll.setDocumentView_(text_view)
        view.addSubview_(scroll)

        # Wire the buttons to a retained handler that runs report generation
        # and PDF export.
        handler = _mood_tip_handler_class().alloc().init()
        handler.app = self
        handler.text_view = text_view
        handler.activity_view = activity_view
        handler.button = button
        handler.pdf_button = pdf_button
        handler.report_text = ""
        handler.report_meta = None
        button.setTarget_(handler)
        button.setAction_("generate:")
        pdf_button.setTarget_(handler)
        pdf_button.setAction_("savePdf:")
        # Keep a strong reference so the handler outlives the modal dialog.
        self._mood_tip_handler = handler

        return view

    def _build_mood_report_prompt(self, activity: str = "") -> str:
        """Recompute the selected range and build the mood-report prompt."""
        self._recompute_range_stats()
        return build_mood_report_prompt(
            self._stats_range_start,
            self._stats_range_end,
            self._range_stats,
            self._hourly_activity,
            self._hourly_emotion,
            activity=activity,
        )

    def _start_mood_report(self, handler) -> None:
        """Begin generating the report for the open Mood Tip window.

        Runs on the main thread (button click). Validates the provider config,
        builds the prompt from the raw log here, then hands the slow network
        call to a background thread so the UI stays responsive while the
        "please wait" message is visible.
        """
        if self._llm_busy.is_set():
            return
        provider = self._ai_provider.get("provider", DEFAULT_AI_PROVIDER)
        config = self._ai_provider_values(provider)
        error = ai_provider_config_error(provider, config)
        if error:
            handler.text_view.setString_(
                f"Please set up your AI provider first ({error}).\n"
                "Use the “AI Provider…” menu to configure it."
            )
            return
        prompt = self._build_mood_report_prompt(
            activity=str(handler.activity_view.string() or "").strip()
        )
        handler.report_meta = self._collect_report_meta(provider, config)
        self._llm_busy.set()
        handler.button.setEnabled_(False)
        handler.text_view.setString_(MOOD_TIP_WAIT)
        threading.Thread(
            target=self._mood_tip_worker,
            args=(provider, config, prompt, handler),
            daemon=True,
        ).start()

    def _mood_tip_worker(self, provider: str, config: dict, prompt: str, handler) -> None:
        """Background: call the LLM and post the result back to the window."""
        try:
            message = call_llm(provider, config, prompt)
        except (OSError, ValueError) as exc:
            message = f"{MOOD_TIP_ERROR_PREFIX}\n{exc}"
        self._llm_busy.clear()
        self._post_mood_result(handler, message)

    def _post_mood_result(self, handler, message: str) -> None:
        """Apply the report to the window on the main thread.

        The report is produced while a modal NSAlert is open, so the update is
        scheduled in the modal run-loop modes — a plain main-thread selector
        would not fire until the dialog closed.
        """
        from AppKit import NSModalPanelRunLoopMode
        from Foundation import NSArray, NSDefaultRunLoopMode

        modes = NSArray.arrayWithObjects_(
            NSModalPanelRunLoopMode, NSDefaultRunLoopMode, None
        )
        handler.performSelectorOnMainThread_withObject_waitUntilDone_modes_(
            "showResult:", message, False, modes
        )

    def _collect_report_meta(self, provider: str, config: dict) -> dict:
        """Snapshot the selected range's stats for the PDF report header.

        Returns the generation date, the date range, the total face-scanning
        time, a per-emotion breakdown (times, share, duration) and the AI
        provider/model used. Pure Python (no AppKit) so it stays testable.
        """
        stats = self._range_stats
        total = sum(entry.get("seconds", 0.0) for entry in stats.values())
        total_count = 0
        emotions = []
        for key in STAT_KEYS:
            entry = stats.get(key, {"seconds": 0.0, "count": 0})
            seconds = entry.get("seconds", 0.0)
            count = entry.get("count", 0)
            total_count += count
            emotions.append(
                {
                    "key": key,
                    "emoji": STAT_EMOJI.get(key, ""),
                    "name": key.title(),
                    "count": count,
                    "pct": (seconds / total * 100.0) if total else 0.0,
                    "duration": format_duration(seconds),
                }
            )
        emotion_count = sum(
            1 for key in REPORT_EMOTIONS if stats.get(key, {}).get("count", 0) > 0
        )
        end = self._stats_range_end or datetime.now()
        return {
            "generated": format_datetime(datetime.now()),
            "range_start": format_datetime(self._stats_range_start),
            "range_end": format_datetime(end),
            "total_duration": format_duration(total),
            "emotions": emotions,
            "emotion_count": emotion_count,
            "totals": {
                "count": total_count,
                "pct": 100.0 if total else 0.0,
                "duration": format_duration(total),
            },
            "provider": provider,
            "model": config.get("model", ""),
        }

    def _finish_mood_report(self, handler, message: str) -> None:
        """Show the finished report (main thread) and re-enable the button.

        A successful report also stores its text on the handler and enables the
        "Save as PDF" button; an error leaves PDF export disabled.
        """
        text = str(message)
        handler.text_view.setString_(text)
        handler.button.setEnabled_(True)
        is_report = not text.startswith(MOOD_TIP_ERROR_PREFIX)
        handler.report_text = text if is_report else ""
        if not is_report:
            handler.report_meta = None
        pdf_button = getattr(handler, "pdf_button", None)
        if pdf_button is not None:
            pdf_button.setEnabled_(is_report)
        if is_report:
            self._send_notification("mood_tip_generated")

    def _save_mood_report_pdf(self, handler) -> None:
        """Save the current report to a user-chosen PDF file.

        Opens a native save panel (nested in the open Mood Tip modal) and writes
        a styled PDF (branded header + the report body). No-ops if no report
        exists yet.
        """
        text = getattr(handler, "report_text", "")
        if not text:
            return
        from AppKit import NSApp, NSModalResponseOK, NSSavePanel

        panel = NSSavePanel.savePanel()
        panel.setNameFieldStringValue_(MOOD_TIP_PDF_NAME)
        try:
            import UniformTypeIdentifiers

            panel.setAllowedContentTypes_([UniformTypeIdentifiers.UTTypePDF])
        except Exception:  # noqa: BLE001 - older macOS lacks UniformTypeIdentifiers
            panel.setAllowedFileTypes_(["pdf"])
        NSApp.activateIgnoringOtherApps_(True)
        if panel.runModal() != NSModalResponseOK:
            return
        url = panel.URL()
        if url is not None and write_report_pdf(
            text, getattr(handler, "report_meta", None), url
        ):
            self._send_notification("mood_tip_pdf_exported")

    def toggle_pause(self, _sender) -> None:
        self._paused = not self._paused
        self._worker.set_paused(self._paused)
        self._worker.set_gestures_active(not self._paused)
        if self._paused:
            self._reset_privacy()
            self._pause_item.title = "Resume"
            set_symbol_icon(self._pause_item, "play.fill")
            self._set_menubar(self._icon_path, "⏸️")
            self._detected_item.title = "Detected: paused"
            self._send_notification("app_paused")
        else:
            self._pause_item.title = "Pause"
            set_symbol_icon(self._pause_item, PAUSE_SYMBOL)
            self._send_notification("app_resumed")

    def grant_camera(self, _sender) -> None:
        status = camera_authorization_status()
        if status is None:
            rumps.alert("Camera", "Camera control is unavailable in this build.")
        elif status == 0:
            # Not determined yet → trigger the macOS permission prompt.
            request_camera_access()
        elif status == 3:
            rumps.alert("Camera", "Camera access is already granted. ✅")
        else:
            # Denied or restricted → can't re-prompt, open Settings instead.
            open_camera_settings()

    def buy_me_a_coffee(self, _sender) -> None:
        """Open the Buy Me a Coffee page in the default browser."""
        subprocess.run(["open", BMC_URL], check=False)

    def _apply_license_visibility(self) -> None:
        """Sync menu visibility and status text with the current license state.

        Activate is shown only while unlicensed; Deactivate only while
        licensed; the Buy Me a Coffee tip jar is hidden once licensed.
        """
        active = self._license_active
        self._license_activate_item.hidden = active
        self._license_deactivate_item.hidden = not active
        # Buy is only useful before purchasing; hide it once licensed.
        self._license_buy_item.hidden = active
        self._bmc_menu.hidden = active
        self._license_status_item.title = (
            "Status: Licensed ✓" if active else "Status: Not licensed"
        )
        # License details: shown only while licensed.
        self._license_key_item.hidden = not active
        self._license_device_item.hidden = not active
        if active:
            with self._license_lock:
                key = self._license.get("license_key", "")
                device = self._license.get("instance_name", "")
            self._license_key_item.title = f"Key: {mask_license_key(key)}"
            self._license_device_item.title = (
                f"Device: {device}" if device else "Device: —"
            )
        # Custom date ranges are licensed: if the license is gone while a custom
        # range is active, re-pin to the live last-24-hours window.
        if not active and getattr(self, "_stats_live_24h", True) is False:
            self._stats_live_24h = True
            self._stats_live_item.state = True
            self._set_default_range()
            self._apply_range_lock()
            self._recompute_range_stats()
            self._update_stats_menu()

    def _consume_license_updates(self) -> None:
        """Apply any pending license state change on the main thread.

        Background license threads only mutate the shared license fields and
        set ``_license_dirty``; the actual menu update and any user-facing
        alert happen here, on the main (UI) thread.
        """
        if not self._license_dirty.is_set():
            return
        self._license_dirty.clear()
        self._apply_license_visibility()
        with self._license_lock:
            alert = self._license_alert
            self._license_alert = None
            notification_event = self._license_notification_event
            self._license_notification_event = None
        if notification_event:
            self._send_notification(notification_event)
        if alert:
            rumps.alert(LICENSE_ALERT_TITLE, alert)

    @rumps.timer(LICENSE_RECHECK_INTERVAL)
    def _periodic_license_check(self, _timer) -> None:
        """Periodically re-validate an active license while the app runs."""
        if self._license_active and not self._license_busy.is_set():
            threading.Thread(target=self._recheck_license, daemon=True).start()

    def _recheck_license(self) -> None:
        """Background: confirm the stored license is still valid (fallback).

        If Lemon Squeezy reports the license as invalid, the activation is
        cleared locally and the menu falls back to the unlicensed state. A
        network/server error is treated as transient and left untouched.
        """
        with self._license_lock:
            key = self._license.get("license_key", "")
            instance_id = self._license.get("instance_id", "")
        if validate_license(key, instance_id) != LICENSE_INVALID:
            # Valid, or could not reach the server (transient) → keep as-is.
            return
        clear_license()
        with self._license_lock:
            self._license = {}
            self._license_active = False
            self._license_notification_event = "license_deactivated"
        self._license_dirty.set()

    def buy_license(self, _sender) -> None:
        """Open the Lemon Squeezy storefront to purchase a license."""
        subprocess.run(["open", LICENSE_BUY_URL], check=False)

    def restore_license(self, _sender) -> None:
        """Open the Lemon Squeezy customer portal to find a past order."""
        subprocess.run(["open", LICENSE_RESTORE_URL], check=False)

    def activate_license_dialog(self, _sender) -> None:
        """Prompt for a license key and activate it (network call off-thread)."""
        if self._license_busy.is_set():
            return
        window = rumps.Window(
            title="Moodito License",
            message="Enter your license key:",
            default_text="",
            ok="Activate",
            cancel="Cancel",
            dimensions=(320, 24),
        )
        response = window.run()
        if response.clicked != 1:
            return
        key = response.text.strip()
        if not key:
            return
        self._license_busy.set()
        self._license_status_item.title = "Status: Activating…"
        threading.Thread(
            target=self._activate_worker, args=(key,), daemon=True
        ).start()

    def _activate_worker(self, key: str) -> None:
        """Background: activate ``key`` and stage the result for the UI thread."""
        instance_name = license_instance_name()
        ok, message, instance_id = activate_license(key, instance_name)
        if ok:
            license_data = {
                "license_key": key,
                "instance_id": instance_id,
                "instance_name": instance_name,
            }
            save_license(license_data)
            with self._license_lock:
                self._license = license_data
                self._license_active = True
                self._license_alert = "License activated. Thank you! 🎉"
                self._license_notification_event = "license_activated"
        else:
            with self._license_lock:
                self._license_alert = f"Could not activate license:\n{message}"
        self._license_busy.clear()
        self._license_dirty.set()

    def deactivate_license_action(self, _sender) -> None:
        """Deactivate the current license (network call off-thread)."""
        if self._license_busy.is_set():
            return
        with self._license_lock:
            key = self._license.get("license_key", "")
            instance_id = self._license.get("instance_id", "")
        self._license_busy.set()
        self._license_status_item.title = "Status: Deactivating…"
        threading.Thread(
            target=self._deactivate_worker, args=(key, instance_id), daemon=True
        ).start()

    def _deactivate_worker(self, key: str, instance_id: str) -> None:
        """Background: deactivate the license and stage the UI-thread result."""
        ok, message = deactivate_license(key, instance_id)
        if ok:
            clear_license()
            with self._license_lock:
                self._license = {}
                self._license_active = False
                self._license_alert = "License deactivated."
                self._license_notification_event = "license_deactivated"
        else:
            with self._license_lock:
                self._license_alert = f"Could not deactivate license:\n{message}"
        self._license_busy.clear()
        self._license_dirty.set()

    def export_csv(self, _sender) -> None:
        """Export the raw detection log for the selected date range to a CSV
        file in the Downloads folder."""
        # Flush any buffered samples first so the export includes everything.
        if not self._flush_raw_buffer():
            self._deliver_notification(
                "csv_export_failed",
                "Moodito",
                "Export failed",
                "Recent detection data could not be written. Check available "
                "disk space and try again.",
            )
            return
        start = self._stats_range_start
        end = self._stats_range_end if self._stats_range_end is not None else datetime.now()
        downloads = os.path.join(os.path.expanduser("~"), "Downloads")
        filename = f"moodito-raw-{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
        path = os.path.join(downloads, filename)
        try:
            with open(path, "w", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                writer.writerow(RAW_HEADER)
                if os.path.exists(RAW_PATH):
                    with open(RAW_PATH, newline="", encoding="utf-8") as src:
                        reader = csv.reader(src)
                        next(reader, None)  # skip the header row
                        for row in reader:
                            if not row:
                                continue
                            ts = parse_iso_datetime(row[0])
                            if ts is None or ts < start or ts > end:
                                continue
                            writer.writerow(row)
        except OSError as exc:
            self._deliver_notification(
                "csv_export_failed", "Moodito", "Export failed", str(exc)
            )
            return
        # Reveal the exported file in Finder.
        subprocess.run(["open", "-R", path], check=False)
        self._send_notification("csv_downloaded", f"Saved {filename} in Downloads.")

    def reset_stats(self, _sender) -> None:
        """Clear all accumulated statistics and the raw detection log.

        Erasing is irreversible, so the user is asked to confirm first.
        """
        confirmed = rumps.alert(
            STATS_ERASE_TITLE,
            "This permanently deletes all of your recorded statistics and "
            "detection history. This action cannot be undone.\n\n"
            "Are you sure you want to erase everything?",
            ok="Erase",
            cancel="Cancel",
        )
        if not confirmed:
            return
        self._stats = {
            key: {"seconds": 0.0, "count": 0} for key in STAT_KEYS
        }
        self._last_emotion = None
        self._raw_buffer.clear()
        try:
            os.remove(RAW_PATH)
        except OSError:
            pass
        self._stats_started_at = datetime.now().isoformat(timespec="seconds")
        save_stats(self._stats, self._stats_started_at)
        self._set_default_range()
        self._recompute_range_stats()
        self._update_stats_menu()
        self._send_notification("data_erased")

    def quit_app(self, _sender) -> None:
        if not self._reset_privacy():
            stay_open = rumps.alert(
                PRIVACY_NOTIFICATION_TITLE,
                "Moodito could not restore one or more audio or display "
                "settings. Staying open lets it retry automatically. Quit "
                "anyway only if you will restore them manually.",
                ok="Stay Open",
                cancel="Quit Anyway",
            )
            if stay_open:
                return
        save_stats(self._stats, self._stats_started_at)
        if not self._flush_raw_buffer():
            rumps.alert(
                "Moodito",
                "Recent detection data could not be saved. Check available "
                "disk space and try quitting again.",
            )
            return
        self._worker.stop()
        self._send_notification("app_quit")
        rumps.quit_application()


def installed_app_is_running() -> bool:
    """Return whether the canonical installed Moodito executable is running."""
    try:
        from AppKit import NSRunningApplication

        applications = NSRunningApplication.runningApplicationsWithBundleIdentifier_(
            APP_BUNDLE_IDENTIFIER
        )
        installed_root = f"{os.path.realpath(INSTALLED_APP_PATH)}{os.sep}"
        for application in applications:
            executable_url = application.executableURL()
            if executable_url is None:
                continue
            executable_path = str(executable_url.path())
            if os.path.realpath(executable_path).startswith(installed_root):
                return True
    except Exception:  # noqa: BLE001 - redirect remains best-effort
        pass
    return False


def redirect_to_installed_app() -> bool:
    """Redirect a non-installed packaged copy to the canonical app bundle."""
    if not getattr(sys, "frozen", False) or not os.path.isdir(INSTALLED_APP_PATH):
        return False
    current_bundle = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.realpath(sys.executable)))
    )
    if os.path.realpath(current_bundle) == os.path.realpath(INSTALLED_APP_PATH):
        return False
    if installed_app_is_running():
        return True
    try:
        subprocess.Popen(
            ["open", "-n", INSTALLED_APP_PATH],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    return True


def main() -> None:
    if redirect_to_installed_app():
        return
    # Validate the emoji table is wired up (cheap sanity check at startup).
    assert "happy" in EMOTION_EMOJI
    # Ask for camera access up front so macOS shows the permission prompt.
    request_camera_access()
    MooditoApp().run()


if __name__ == "__main__":
    main()
