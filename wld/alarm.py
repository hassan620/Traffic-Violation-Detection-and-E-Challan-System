"""Non-blocking alarm sound (pygame), with a terminal-bell fallback."""
from __future__ import annotations

import math
import os
import struct
import tempfile
import time
import wave
from pathlib import Path


def _write_beep(path: Path, freq=880.0, seconds=0.6, rate=22050) -> None:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        # two short beeps
        frames = bytearray()
        for i in range(n):
            on = (i // int(rate * 0.15)) % 2 == 0
            v = int(12000 * math.sin(2 * math.pi * freq * i / rate)) if on else 0
            frames += struct.pack("<h", v)
        w.writeframes(bytes(frames))


class Alarm:
    def __init__(self, enabled: bool = True, cooldown_s: float = 2.0):
        self.enabled = enabled
        self.cooldown = cooldown_s
        self._last = 0.0
        self._sound = None
        if not enabled:
            return
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame

            pygame.mixer.init()
            path = Path(tempfile.gettempdir()) / "wld_alarm.wav"
            if not path.exists():
                _write_beep(path)
            self._sound = pygame.mixer.Sound(str(path))
        except Exception as e:  # no audio device, pygame missing, ...
            print(f"[alarm] sound unavailable ({e}); using terminal bell")

    def ring(self) -> None:
        if not self.enabled or time.monotonic() - self._last < self.cooldown:
            return
        self._last = time.monotonic()
        if self._sound is not None:
            self._sound.play()
        else:
            print("\a", end="", flush=True)
