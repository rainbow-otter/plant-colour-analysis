"""Tests for src/app_paths.py: per-OS app data directory resolution.

Every test patches Path.home() to a pytest tmp_path so nothing here ever
touches the real user's ~/Library/Application Support or %APPDATA%.
"""
import yaml
import pytest

from src import app_paths


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch):
    monkeypatch.setattr(app_paths.Path, 'home', classmethod(lambda cls: tmp_path))
    return tmp_path


class TestIsFrozen:
    def test_false_when_running_from_source(self):
        assert app_paths.is_frozen() is False


class TestGetAppDataDir:
    def test_macos_location(self, fake_home, monkeypatch):
        monkeypatch.setattr(app_paths.sys, 'platform', 'darwin')
        app_dir = app_paths.get_app_data_dir()
        assert app_dir == fake_home / 'Library' / 'Application Support' / 'PlantColorAnalysis'
        assert app_dir.is_dir()

    def test_windows_location_uses_appdata_env(self, fake_home, monkeypatch):
        monkeypatch.setattr(app_paths.sys, 'platform', 'win32')
        monkeypatch.setenv('APPDATA', str(fake_home / 'AppData' / 'Roaming'))
        app_dir = app_paths.get_app_data_dir()
        assert app_dir == fake_home / 'AppData' / 'Roaming' / 'PlantColorAnalysis'
        assert app_dir.is_dir()


class TestGetUserConfigPath:
    def test_seeds_user_config_from_bundled_template_on_first_run(self, fake_home, monkeypatch):
        bundled = fake_home / 'bundled_config.yaml'
        bundled.write_text(yaml.safe_dump({'input_folder': './test_data',
                                            'output_folder': './output'}))
        monkeypatch.setattr(app_paths, 'get_bundled_default_config_path', lambda: bundled)

        user_config_path = app_paths.get_user_config_path()

        assert user_config_path.exists()
        config = yaml.safe_load(user_config_path.read_text())
        assert config['input_folder'] == str(fake_home)
        assert config['output_folder'] == str(fake_home / 'PlantColorAnalysis_output')

    def test_existing_user_config_is_not_overwritten(self, fake_home, monkeypatch):
        bundled = fake_home / 'bundled_config.yaml'
        bundled.write_text(yaml.safe_dump({'input_folder': './test_data'}))
        monkeypatch.setattr(app_paths, 'get_bundled_default_config_path', lambda: bundled)

        first = app_paths.get_user_config_path()
        first.write_text(yaml.safe_dump({'input_folder': '/custom/path'}))

        second = app_paths.get_user_config_path()
        assert second == first
        config = yaml.safe_load(second.read_text())
        assert config['input_folder'] == '/custom/path'
