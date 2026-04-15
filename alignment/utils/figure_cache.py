"""Tiny image cache for manuscript figure rendering.

Stores PNG bytes in a single pickle file so expensive rasterized panel
renders can be reused across layout tweaks.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
from pathlib import Path
from typing import Callable, Dict, Any

from PIL import Image


class FigureImageCache:
    """Cache PNG image layers on disk.

    The cache file stores a mapping from a stable hash to:
      - spec: the JSON-serializable render spec
      - png:  encoded PNG bytes
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.entries: Dict[str, Dict[str, Any]] = {}
        self._dirty = False
        self.load()

    @staticmethod
    def _normalize_spec(spec: Dict[str, Any]) -> str:
        return json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)

    @classmethod
    def key_for(cls, spec: Dict[str, Any]) -> str:
        payload = cls._normalize_spec(spec).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()

    def load(self) -> None:
        if not self.path.exists():
            self.entries = {}
            self._dirty = False
            return
        with self.path.open("rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and "entries" in data:
            self.entries = data["entries"]
        elif isinstance(data, dict):
            self.entries = data
        else:
            self.entries = {}
        self._dirty = False

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as f:
            pickle.dump({"entries": self.entries}, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._dirty = False

    @staticmethod
    def image_to_png_bytes(img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def png_bytes_to_image(png_bytes: bytes) -> Image.Image:
        return Image.open(io.BytesIO(png_bytes)).convert("RGBA")

    def get_image(self, spec: Dict[str, Any], renderer: Callable[[], Image.Image], *, force: bool = False) -> Image.Image:
        key = self.key_for(spec)
        entry = self.entries.get(key)
        if not force and entry and entry.get("spec") == spec and entry.get("png"):
            return self.png_bytes_to_image(entry["png"])

        img = renderer()
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        self.entries[key] = {
            "spec": spec,
            "png": self.image_to_png_bytes(img),
        }
        self._dirty = True
        return img
