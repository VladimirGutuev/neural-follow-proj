from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from app.config import settings


@dataclass
class SharedState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    latest_jpeg: bytes | None = None
    latest_result: dict[str, Any] = field(default_factory=dict)
    running: bool = False
    mode: str = settings.default_mode
    last_error: str | None = None

    def update(self, jpeg: bytes, result: dict[str, Any]) -> None:
        with self.lock:
            self.latest_jpeg = jpeg
            self.latest_result = result

    def snapshot(self) -> tuple[bytes | None, dict[str, Any]]:
        with self.lock:
            return self.latest_jpeg, dict(self.latest_result)


state = SharedState()
