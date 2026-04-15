"""
Centralized config loader for ToothGenNet Alignment.

Loads all YAML configs from instance/config/ and provides
dot-notation access to settings.

Usage:
    from alignment.config_loader import cfg

    # Project paths (auto-resolved to absolute Path objects)
    path = cfg.project.datasets.training
    fdi16 = cfg.project.datasets.fdi16

    # Constants
    scale = cfg.project.constants.global_scale

    # Modelling defaults
    lr = cfg.modelling.training.lr

    # Webapp
    models = cfg.webapp.available_models

Config files are created with defaults if missing.
"""

import threading
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).parent.parent

CONFIG_DIR = PROJECT_ROOT / 'instance' / 'config'

# Keys in project.yaml whose values are relative paths to resolve
_PATH_SECTIONS = {'datasets', 'output'}


class ConfigNamespace:
    """Dot-notation access to nested dict."""

    def __init__(self, data: dict, resolve_paths: bool = False):
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, ConfigNamespace(
                    value, resolve_paths=(key in _PATH_SECTIONS)))
            elif resolve_paths and isinstance(value, str):
                setattr(self, key, PROJECT_ROOT / value)
            else:
                setattr(self, key, value)

    def __repr__(self):
        attrs = {k: v for k, v in self.__dict__.items()
                 if not k.startswith('_')}
        return f"ConfigNamespace({attrs})"

    def get(self, key, default=None):
        return getattr(self, key, default)

    def to_dict(self):
        result = {}
        for k, v in self.__dict__.items():
            if isinstance(v, ConfigNamespace):
                result[k] = v.to_dict()
            else:
                result[k] = v
        return result


class Config:
    """Lazy-loaded singleton config that reads all YAML files."""

    def __init__(self):
        self._loaded = False
        self._lock = threading.Lock()
        self._project = None
        self._modelling = None
        self._webapp = None

    def _ensure_loaded(self):
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._project = self._load_yaml('project.yaml', resolve_paths=True)
            self._modelling = self._load_yaml('modelling.yaml')
            self._webapp = self._load_yaml('webapp.yaml')
            self._loaded = True

    def _load_yaml(self, filename, resolve_paths=False):
        path = CONFIG_DIR / filename
        if not path.exists():
            return ConfigNamespace({})
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return ConfigNamespace(data, resolve_paths=resolve_paths)

    @property
    def project(self) -> ConfigNamespace:
        self._ensure_loaded()
        return self._project

    @property
    def modelling(self) -> ConfigNamespace:
        self._ensure_loaded()
        return self._modelling

    @property
    def webapp(self) -> ConfigNamespace:
        self._ensure_loaded()
        return self._webapp

    def reload(self):
        """Force reload all configs."""
        with self._lock:
            self._loaded = False
        self._ensure_loaded()


# Singleton instance
cfg = Config()
