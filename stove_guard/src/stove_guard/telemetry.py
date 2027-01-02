"""Bounded host polling shared by the desktop and web monitoring panels."""
import subprocess
import threading
import time

_lock = threading.Lock()
_sample = {}
_expires = 0


def resources():
    global _sample, _expires
    with _lock:
        if time.monotonic() < _expires:
            return _sample
        result = {}
        try:
            import psutil

            result["cpu"] = psutil.cpu_percent(interval=0.12)
            result["ram"] = psutil.virtual_memory().percent
        except (ImportError, OSError):
            pass
        try:
            command = [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ]
            raw = subprocess.check_output(
                command,
                timeout=2,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            gpu, used, total = map(int, raw.strip().split(b","))
            result.update(gpu=gpu, used=used, total=total)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        _sample, _expires = result, time.monotonic() + 4
        return result
