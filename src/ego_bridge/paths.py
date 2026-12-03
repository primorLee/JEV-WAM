"""Configurable file-system locations.

No path in this release refers to a specific machine. Every location is either
a command-line argument or one of the environment variables below. Unset
variables fall back to directories inside the repository checkout.

    EGO_DATA_ROOT        raw datasets (default: <repo>/data)
    EGO_OUTPUT_ROOT      generated datasets, runs and reports (default: <repo>/output)
    EGO_MODELS_DIR       downloaded model weights (default: <repo>/models)
    EGO_THIRD_PARTY_DIR  upstream source checkouts (default: <repo>/third_party)
    QWEN_MODEL_DIR       local Qwen3.5-4B snapshot (default: $EGO_MODELS_DIR/Qwen3.5-4B)
    ROBOTWIN_ASSETS_DIR  RoboTwin aloha-agilex embodiment assets
                         (default: $EGO_THIRD_PARTY_DIR/RoboTwin_assets/embodiments/aloha-agilex)

JSON configuration values may contain ``${NAME}`` placeholders for these (or
any other) environment variables. Relative values are resolved against the
repository root.
"""
import os
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]

_DEFAULTS = {
    'EGO_DATA_ROOT': lambda: REPO_ROOT / 'data',
    'EGO_OUTPUT_ROOT': lambda: REPO_ROOT / 'output',
    'EGO_MODELS_DIR': lambda: REPO_ROOT / 'models',
    'EGO_THIRD_PARTY_DIR': lambda: REPO_ROOT / 'third_party',
    'QWEN_MODEL_DIR': lambda: env_path('EGO_MODELS_DIR') / 'Qwen3.5-4B',
    'ROBOTWIN_ASSETS_DIR': lambda: env_path('EGO_THIRD_PARTY_DIR') / 'RoboTwin_assets/embodiments/aloha-agilex',
}


def env_path(name):
    """Return the directory named by an environment variable or its default."""
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser().resolve()
    if name not in _DEFAULTS:
        raise KeyError(f'Environment variable {name} is not set and has no default')
    return _DEFAULTS[name]()


def data_root():
    return env_path('EGO_DATA_ROOT')


def output_root():
    return env_path('EGO_OUTPUT_ROOT')


def models_dir():
    return env_path('EGO_MODELS_DIR')


def third_party_dir():
    return env_path('EGO_THIRD_PARTY_DIR')


def qwen_model_dir():
    return env_path('QWEN_MODEL_DIR')


_PLACEHOLDER = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')


def expand(value):
    """Expand ``${NAME}`` placeholders in a configured path.

    Unset variables with a documented default use that default; any other unset
    variable is an error rather than a silently empty path component.
    """
    if value is None:
        return None
    text = _PLACEHOLDER.sub(lambda match: str(env_path(match.group(1))), str(value))
    path = Path(text).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path
