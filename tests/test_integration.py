"""End-to-end tests driving the full PlantColorAnalyzer pipeline (load ->
color-correct -> segment -> analyze -> export) against synthetic photos,
rather than any single module in isolation.
"""
import copy

import cv2
import pandas as pd
import pytest

from main import PlantColorAnalyzer


def _build_config(base_config, input_dir, output_dir, debug=False):
    config = copy.deepcopy(base_config)
    config['input_folder'] = str(input_dir)
    config['output_folder'] = str(output_dir)
    config['output']['debug'] = debug
    config['processing']['show_progress'] = False
    return config


@pytest.fixture
def analyzer_factory(tmp_path, base_config):
    def make(debug=False):
        input_dir = tmp_path / 'input'
        output_dir = tmp_path / 'output'
        input_dir.mkdir()
        config = _build_config(base_config, input_dir, output_dir, debug=debug)
        return config, input_dir, output_dir
    return make


class TestFullPipelineSuccess:
    def test_processes_photo_with_chart_and_plant(self, analyzer_factory, synthetic_photo_with_plant):
        config, input_dir, output_dir = analyzer_factory()
        photo, _ = synthetic_photo_with_plant
        cv2.imwrite(str(input_dir / 'sample.jpg'), photo)

        messages = []
        analyzer = PlantColorAnalyzer(config=config, log_callback=messages.append)
        analyzer.run()

        csv_path = output_dir / 'data.csv'
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert len(df) == 1

        row = df.iloc[0]
        assert row['filename'] == 'sample'
        assert bool(row['chart_detected']) is True
        assert bool(row['color_correction_applied']) is True
        assert row['plant_area_px'] > 0
        assert row['cm_per_pixel'] > 0

        assert (output_dir / 'plants' / 'sample_plant.png').exists()
        assert (output_dir / 'normalized' / 'sample_normalized.jpg').exists()
        assert (output_dir / 'processing_log.txt').exists()

    def test_png_input_processes_identically_to_jpg(self, analyzer_factory, synthetic_photo_with_plant):
        """Regression test for PNG input support: the same synthetic photo,
        saved as .png instead of .jpg, must flow through the whole pipeline
        the same way (loader.py's SUPPORTED_EXTENSIONS includes .png).
        """
        config, input_dir, output_dir = analyzer_factory()
        photo, _ = synthetic_photo_with_plant
        cv2.imwrite(str(input_dir / 'sample.png'), photo)

        analyzer = PlantColorAnalyzer(config=config, log_callback=lambda _msg: None)
        analyzer.run()

        df = pd.read_csv(output_dir / 'data.csv')
        assert len(df) == 1
        assert bool(df.iloc[0]['chart_detected']) is True

    def test_debug_mode_writes_debug_images(self, analyzer_factory, synthetic_photo_with_plant):
        config, input_dir, output_dir = analyzer_factory(debug=True)
        photo, _ = synthetic_photo_with_plant
        cv2.imwrite(str(input_dir / 'sample.jpg'), photo)

        analyzer = PlantColorAnalyzer(config=config, log_callback=lambda _msg: None)
        analyzer.run()

        debug_dir = output_dir / 'debug'
        assert (debug_dir / 'sample_chart_detected.jpg').exists()
        assert (debug_dir / 'sample_chart_patch_grid.jpg').exists()
        assert (debug_dir / 'sample_mask_after_correction.jpg').exists()


class TestFullPipelineFailureModes:
    def test_no_plant_in_frame_is_logged_as_failed(self, analyzer_factory, synthetic_chart_only_photo):
        config, input_dir, output_dir = analyzer_factory()
        photo, _ = synthetic_chart_only_photo
        cv2.imwrite(str(input_dir / 'empty.jpg'), photo)

        messages = []
        analyzer = PlantColorAnalyzer(config=config, log_callback=messages.append)
        analyzer.run()

        df = pd.read_csv(output_dir / 'data.csv')
        assert len(df) == 0
        assert any('Plant not detected' in m for m in messages)

    def test_should_continue_stops_processing_early(self, analyzer_factory, synthetic_photo_with_plant):
        config, input_dir, output_dir = analyzer_factory()
        photo, _ = synthetic_photo_with_plant
        cv2.imwrite(str(input_dir / 'a.jpg'), photo)
        cv2.imwrite(str(input_dir / 'b.jpg'), photo)

        analyzer = PlantColorAnalyzer(config=config, log_callback=lambda _msg: None,
                                       should_continue=lambda: False)
        analyzer.run()

        df = pd.read_csv(output_dir / 'data.csv')
        assert len(df) == 0
