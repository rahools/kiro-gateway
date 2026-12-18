"""Load the gateway's ``.env`` file.

By default the gateway reads ``.env`` the way ``python-dotenv`` finds it
(searching upward from the calling module's directory). A launcher that runs
the gateway from a read-only location, such as the macOS menu bar app bundle,
points it at a writable file instead with ``KIRO_GATEWAY_ENV_FILE``.

Variables already present in the environment always win over the file
(``override=False``), exactly as before.
"""
from __future__ import annotations

import os
from pathlib import Path

from loguru import logger

ENV_FILE_VAR = "KIRO_GATEWAY_ENV_FILE"


def load_env_file() -> Path | None:
    """Load ``.env`` into ``os.environ`` without overriding existing variables.

    Uses the path in ``KIRO_GATEWAY_ENV_FILE`` when it is set and non-empty;
    otherwise keeps python-dotenv's default discovery. Must run before
    :mod:`kiro.config` is imported, because config values are read at import.

    Returns:
        The explicit file that was loaded, or ``None`` when the default
        discovery was used, the explicit file does not exist, or python-dotenv
        is not installed.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is optional at runtime
        return None

    explicit = os.environ.get(ENV_FILE_VAR, "").strip()
    if not explicit:
        load_dotenv()
        return None

    path = Path(explicit).expanduser()
    if not path.is_file():
        logger.warning(
            f"{ENV_FILE_VAR}={explicit} does not exist or is not a file; "
            "continuing with the process environment only."
        )
        return None
    load_dotenv(dotenv_path=path, override=False)
    logger.info(f"Loaded environment from {path}")
    return path


def log_colorize() -> bool:
    """Whether log output should use ANSI colours.

    Follows the https://no-color.org convention: any non-empty ``NO_COLOR``
    disables colour (useful when stderr is redirected to a log file).

    Returns:
        ``False`` when ``NO_COLOR`` is set to a non-empty value, else ``True``.
    """
    return not os.environ.get("NO_COLOR")
