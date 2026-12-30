"""Camera opening helpers with Windows backend fallback."""

from __future__ import annotations

from typing import Any

import cv2


def open_video_capture(source: int | str) -> Any | None:
    """Return the first opened capture, trying common Windows backends."""
    if isinstance(source, str) and source.lower().startswith(("http://", "https://", "rtsp://")):
        # Bound connection and read time so a lost network feed can be reopened or stopped.
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
        ])
        if capture.isOpened():
            return capture
        capture.release()
        return None
    if isinstance(source, int):
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
    else:
        backends = (cv2.CAP_ANY,)
    for backend in backends:
        capture = cv2.VideoCapture(source, backend)
        if capture.isOpened():
            return capture
        capture.release()
    return None
