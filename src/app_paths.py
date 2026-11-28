"""
Per-OS application data/config directory resolution.

When running from source, the app just uses `config.yaml` next to the
scripts, like before. When running as a PyInstaller-packaged app, the
bundle itself is read-only, so the user's config needs to live somewhere
writable outside it — this resolves that location consistently for macOS
and Windows, and seeds it from the bundled default template on first run.
"""
import os
import shutil
import sys
from pathlib import Path

import yaml

APP_NAME = "PlantColorAnalysis"


def is_frozen() -> bool:
    """Return True when running from a PyInstaller-built bundle rather than from source."""
    return getattr(sys, 'frozen', False)


def get_app_data_dir() -> Path:
    """Return this app's per-OS writable data directory, creating it if needed.

    Returns:
        - macOS: ~/Library/Application Support/PlantColorAnalysis/
        - Windows: %APPDATA%/PlantColorAnalysis/
        - Linux (low priority, XDG-ish fallback): ~/.config/PlantColorAnalysis/
    """
    if sys.platform == 'darwin':
        base = Path.home() / 'Library' / 'Application Support'
    elif sys.platform == 'win32':
        base = Path(os.environ.get('APPDATA', str(Path.home())))
    else:
        base = Path.home() / '.config'

    app_dir = base / APP_NAME
    app_dir.mkdir(parents=True, exist_ok=True)
    return app_dir


def get_bundled_default_config_path() -> Path:
    """Locate the default `config.yaml` template, whether running from source or a bundle.

    Returns:
        Path to the read-only template config.yaml (inside the PyInstaller
        bundle's temp extraction dir when frozen, or the repo root when
        running from source).
    """
    if is_frozen():
        base = Path(sys._MEIPASS)  # PyInstaller's extracted-bundle temp dir
    else:
        base = Path(__file__).resolve().parent.parent
    return base / 'config.yaml'


def get_user_config_path() -> Path:
    """Return the path to the user's editable config.yaml, seeding it on first run.

    Only meaningful for a packaged app; source/CLI runs keep using the
    repo's own `config.yaml` directly.

    The bundled template's `input_folder`/`output_folder` (`./test_data`,
    `./output`) are meant for running from a terminal in the project
    directory — they resolve unpredictably for a double-clicked app bundle
    (whose working directory may be `/`, which is read-only on macOS). On
    first seed only, they're rewritten to absolute paths under the user's
    home folder so the app has a writable default without the user having
    to pick a folder before it can run at all.

    Returns:
        Path to a writable config.yaml in `get_app_data_dir()`.
    """
    user_config = get_app_data_dir() / 'config.yaml'
    if not user_config.exists():
        default_config = get_bundled_default_config_path()
        if default_config.exists():
            shutil.copy(default_config, user_config)
            _rewrite_default_folders(user_config)
    return user_config


def _rewrite_default_folders(config_path: Path) -> None:
    """Point a freshly-seeded config's input/output folders at the user's home directory.

    Args:
        config_path: the just-copied user config.yaml to patch in place.
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}

    config['input_folder'] = str(Path.home())
    config['output_folder'] = str(Path.home() / f'{APP_NAME}_output')

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
