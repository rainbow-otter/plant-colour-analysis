"""Tests for src/exporter.py: saving images/CSV and column selection."""
import numpy as np
import pandas as pd
import pytest

from src.exporter import ResultExporter, AVAILABLE_CSV_COLUMNS


@pytest.fixture
def exporter(tmp_path):
    config = {'debug': True, 'plant_format': 'png', 'save_normalized': True}
    return ResultExporter(str(tmp_path / 'output'), config)


class TestSaveImages:
    def test_save_plant_image_uses_configured_format(self, exporter):
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        path = exporter.save_plant_image(img, 'plant1')
        assert path.name == 'plant1_plant.png'
        assert path.exists()

    def test_save_debug_image_saves_when_enabled(self, exporter):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        path = exporter.save_debug_image(img, 'plant1', 'mask')
        assert path.exists()
        assert path.name == 'plant1_mask.jpg'


class TestSaveCsv:
    def test_writes_every_column_by_default(self, tmp_path):
        config = {'debug': False, 'plant_format': 'png', 'save_normalized': False}
        exporter = ResultExporter(str(tmp_path / 'output'), config)
        exporter.add_data_record({key: 1 for key, _, _ in AVAILABLE_CSV_COLUMNS})

        csv_path = exporter.save_csv()
        df = pd.read_csv(csv_path)

        assert list(df.columns) == [key for key, _, _ in AVAILABLE_CSV_COLUMNS]

    def test_respects_csv_columns_selection_and_order(self, tmp_path):
        config = {'debug': False, 'plant_format': 'png', 'save_normalized': False,
                  'csv_columns': ['mean_g', 'filename']}
        exporter = ResultExporter(str(tmp_path / 'output'), config)
        exporter.add_data_record({key: 1 for key, _, _ in AVAILABLE_CSV_COLUMNS})

        csv_path = exporter.save_csv()
        df = pd.read_csv(csv_path)

        assert list(df.columns) == ['mean_g', 'filename']

    def test_drops_unknown_columns_defensively(self, tmp_path):
        config = {'debug': False, 'plant_format': 'png', 'save_normalized': False,
                  'csv_columns': ['filename', 'not_a_real_column']}
        exporter = ResultExporter(str(tmp_path / 'output'), config)
        exporter.add_data_record({key: 1 for key, _, _ in AVAILABLE_CSV_COLUMNS})

        csv_path = exporter.save_csv()
        df = pd.read_csv(csv_path)

        assert list(df.columns) == ['filename']


class TestSummaryStats:
    def test_summary_aggregates_records(self, exporter):
        exporter.add_data_record({'plant_area_px': 100, 'mean_r': 10, 'mean_g': 20, 'mean_b': 30,
                                   'color_correction_applied': True})
        exporter.add_data_record({'plant_area_px': 200, 'mean_r': 30, 'mean_g': 40, 'mean_b': 50,
                                   'color_correction_applied': False})

        summary = exporter.get_summary_stats()

        assert summary['total_images'] == 2
        assert summary['successful_segmentations'] == 2
        assert summary['mean_plant_area'] == 150
        assert summary['color_corrected'] == 1
