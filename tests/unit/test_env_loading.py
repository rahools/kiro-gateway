"""Unit tests for kiro.env_loading — explicit .env path and NO_COLOR."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from kiro.env_loading import ENV_FILE_VAR, load_env_file, log_colorize

_PROBE_KEY = "KIRO_TEST_ENV_LOADING_PROBE"


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove the probe and path variables so each test starts clean."""
    monkeypatch.delenv(_PROBE_KEY, raising=False)
    monkeypatch.delenv(ENV_FILE_VAR, raising=False)
    return monkeypatch


class TestLoadEnvFileSuccess:
    def test_explicit_file_is_loaded(self, clean_env, tmp_path: Path):
        env_file = tmp_path / "gateway.env"
        env_file.write_text(f"{_PROBE_KEY}=from-file\n")
        clean_env.setenv(ENV_FILE_VAR, str(env_file))

        loaded = load_env_file()

        assert loaded == env_file
        assert os.environ[_PROBE_KEY] == "from-file"

    def test_tilde_in_path_is_expanded(self, clean_env, tmp_path: Path):
        env_file = tmp_path / "gateway.env"
        env_file.write_text(f"{_PROBE_KEY}=home\n")
        clean_env.setenv("HOME", str(tmp_path))
        clean_env.setenv(ENV_FILE_VAR, "~/gateway.env")

        assert load_env_file() == env_file
        assert os.environ[_PROBE_KEY] == "home"

    def test_existing_environment_wins_over_file(self, clean_env, tmp_path: Path):
        env_file = tmp_path / "gateway.env"
        env_file.write_text(f"{_PROBE_KEY}=from-file\n")
        clean_env.setenv(ENV_FILE_VAR, str(env_file))
        clean_env.setenv(_PROBE_KEY, "from-env")

        load_env_file()

        assert os.environ[_PROBE_KEY] == "from-env"


class TestLoadEnvFileDefault:
    def test_unset_variable_uses_default_discovery(self, clean_env):
        with patch("dotenv.load_dotenv") as mock_load:
            assert load_env_file() is None
        mock_load.assert_called_once_with()

    def test_blank_variable_uses_default_discovery(self, clean_env):
        clean_env.setenv(ENV_FILE_VAR, "   ")
        with patch("dotenv.load_dotenv") as mock_load:
            assert load_env_file() is None
        mock_load.assert_called_once_with()


class TestLoadEnvFileErrors:
    def test_missing_file_warns_and_does_not_raise(self, clean_env, tmp_path: Path):
        clean_env.setenv(ENV_FILE_VAR, str(tmp_path / "absent.env"))
        with patch("kiro.env_loading.logger") as mock_logger:
            assert load_env_file() is None
        mock_logger.warning.assert_called_once()
        assert _PROBE_KEY not in os.environ

    def test_directory_path_warns_and_does_not_raise(self, clean_env, tmp_path: Path):
        clean_env.setenv(ENV_FILE_VAR, str(tmp_path))
        with patch("kiro.env_loading.logger") as mock_logger:
            assert load_env_file() is None
        mock_logger.warning.assert_called_once()

    def test_missing_file_does_not_fall_back_to_default_discovery(
        self, clean_env, tmp_path: Path
    ):
        clean_env.setenv(ENV_FILE_VAR, str(tmp_path / "absent.env"))
        with patch("dotenv.load_dotenv") as mock_load:
            load_env_file()
        mock_load.assert_not_called()


class TestLogColorize:
    def test_colour_on_by_default(self, monkeypatch):
        monkeypatch.delenv("NO_COLOR", raising=False)
        assert log_colorize() is True

    def test_no_color_disables_colour(self, monkeypatch):
        monkeypatch.setenv("NO_COLOR", "1")
        assert log_colorize() is False

    def test_empty_no_color_keeps_colour(self, monkeypatch):
        monkeypatch.setenv("NO_COLOR", "")
        assert log_colorize() is True
