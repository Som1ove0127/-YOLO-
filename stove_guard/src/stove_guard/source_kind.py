"""Source provenance shared by monitoring, presentation and storage."""
from typing import Any


def source_kind(spec: Any) -> str:
    """Classify the captured source, never the display name or model label."""
    if isinstance(spec, dict):
        kind = str(spec.get("kind", "")).lower()
        if kind in {"sim", "synthetic", "simulated"}:
            return "demo"
        if kind in {"camera", "usb", "http", "mjpeg", "url"}:
            return "live"
        return "video" if kind == "file" else "unknown"
    text = str(spec if spec is not None else "").strip().casefold()
    if text.startswith("synthetic"):
        return "demo"
    if text.isdigit() or text.startswith(("http://", "https://", "rtsp://")):
        return "live"
    if text.startswith(("file:", "fileonce:")) or "/" in text or chr(92) in text or "." in text:
        return "video"
    return "unknown"
