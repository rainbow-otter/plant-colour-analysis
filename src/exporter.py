"""
Export module for saving processed images and data.
"""

import logging
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Single source of truth for every column the pipeline can produce in
# data.csv: (key, Polish label for the GUI checklist, default-enabled).
# `ResultExporter.save_csv` uses the keys; `gui.py`'s CSV column picker uses
# the labels.
AVAILABLE_CSV_COLUMNS = [
    ('filename', 'Nazwa pliku', True),
    ('width_px', 'Szerokość (px)', True),
    ('height_px', 'Wysokość (px)', True),
    ('width_cm', 'Szerokość (cm)', True),
    ('height_cm', 'Wysokość (cm)', True),
    ('mean_r', 'Średnia R', True),
    ('mean_g', 'Średnia G', True),
    ('mean_b', 'Średnia B', True),
    ('median_r', 'Mediana R', True),
    ('median_g', 'Mediana G', True),
    ('median_b', 'Mediana B', True),
    ('std_r', 'Odchylenie std. R', True),
    ('std_g', 'Odchylenie std. G', True),
    ('std_b', 'Odchylenie std. B', True),
    ('mean_l', 'Średnia L (LAB)', True),
    ('mean_a', 'Średnia a (LAB)', True),
    ('mean_b_lab', 'Średnia b (LAB)', True),
    ('plant_area_px', 'Powierzchnia rośliny (px)', True),
    ('plant_area_cm2', 'Powierzchnia rośliny (cm²)', True),
    ('plant_area_cm2_corrected', 'Powierzchnia rośliny po poprawce wysokości (cm²)', True),
    ('plant_area_u_cm2', 'Niepewność standardowa powierzchni (cm²)', True),
    ('plant_area_U_cm2', 'Niepewność rozszerzona powierzchni, k=2 (cm²)', True),
    ('plant_area_U_rel_pct', 'Niepewność rozszerzona powierzchni (%)', True),
    ('u_scale_pct', 'Udział: skala (%)', False),
    ('u_segmentation_pct', 'Udział: segmentacja (%)', False),
    ('u_height_pct', 'Udział: wysokość rośliny (%)', False),
    ('height_correction_applied', 'Zastosowano poprawkę wysokości', False),
    ('plant_width_cm', 'Szerokość rośliny (cm)', True),
    ('plant_height_cm', 'Wysokość rośliny (cm)', True),
    ('cm_per_pixel', 'Skala (cm/px)', True),
    ('chart_detected', 'Wykryto próbnik kolorów', True),
    ('color_correction_applied', 'Zastosowano korekcję kolorów', True),
    ('color_correction_error', 'Błąd korekcji kolorów', True),
]


class ResultExporter:
    """Handles exporting of processed images and data."""

    def __init__(self, output_folder: str, config: dict):
        """
        Initialize result exporter.

        Args:
            output_folder: Base output folder path
            config: Configuration dictionary with output settings
        """
        self.output_folder = Path(output_folder)
        self.config = config

        # Create output directories
        self.images_folder = self.output_folder / 'images'
        self.plants_folder = self.output_folder / 'plants'
        self.normalized_folder = self.output_folder / 'normalized'
        self.debug_folder = self.output_folder / 'debug'

        self.images_folder.mkdir(parents=True, exist_ok=True)
        self.plants_folder.mkdir(parents=True, exist_ok=True)

        if config.get('save_normalized', True):
            self.normalized_folder.mkdir(parents=True, exist_ok=True)

        if config.get('debug', False):
            self.debug_folder.mkdir(parents=True, exist_ok=True)

        # CSV file path
        self.csv_path = self.output_folder / 'data.csv'

        # Data accumulator
        self.data_records = []

    def save_original_image(self, img: np.ndarray, filename: str) -> Path:
        """
        Save original image.

        Args:
            img: Image array
            filename: Base filename (without extension)

        Returns:
            Path to saved file
        """
        output_path = self.images_folder / f'{filename}_original.jpg'
        cv2.imwrite(str(output_path), img)
        return output_path

    def save_normalized_image(self, img: np.ndarray, filename: str) -> Optional[Path]:
        """
        Save normalized image.

        Args:
            img: Normalized image array
            filename: Base filename (without extension)

        Returns:
            Path to saved file or None if not saving normalized images or failed
        """
        if not self.config.get('save_normalized', True):
            return None

        try:
            output_path = self.normalized_folder / f'{filename}_normalized.jpg'

            if img is None or img.size == 0:
                logger.warning(f"Empty normalized image for {filename}")
                return None

            success = cv2.imwrite(str(output_path), img)

            if not success:
                logger.error(f"cv2.imwrite failed for normalized {filename}")
                return None

            return output_path

        except Exception as e:
            logger.error(f"Error saving normalized image {filename}: {e}")
            return None

    def save_plant_image(self, img: np.ndarray, filename: str) -> Optional[Path]:
        """
        Save extracted plant image with transparency.

        Args:
            img: Plant image with alpha channel (BGRA)
            filename: Base filename (without extension)

        Returns:
            Path to saved file or None if failed
        """
        try:
            plant_format = self.config.get('plant_format', 'png')
            output_path = self.plants_folder / f'{filename}_plant.{plant_format}'

            # Verify image is valid
            if img is None or img.size == 0:
                logger.warning(f"Empty plant image for {filename}")
                return None

            # Save
            success = cv2.imwrite(str(output_path), img)

            if not success:
                logger.error(f"cv2.imwrite failed for {filename}")
                return None

            # Verify file was created
            if not output_path.exists():
                logger.error(f"File not created: {output_path}")
                return None

            return output_path

        except Exception as e:
            logger.error(f"Error saving plant image {filename}: {e}")
            return None

    def save_debug_image(self, img: np.ndarray, filename: str, suffix: str) -> Optional[Path]:
        """
        Save debug/visualization image.

        Args:
            img: Image array
            filename: Base filename
            suffix: Suffix to add to filename (e.g., 'mask', 'chart')

        Returns:
            Path to saved file or None if debug mode disabled
        """
        if not self.config.get('debug', False):
            return None

        output_path = self.debug_folder / f'{filename}_{suffix}.jpg'
        cv2.imwrite(str(output_path), img)
        return output_path

    def add_data_record(self, record: Dict):
        """
        Add data record for CSV export.

        Args:
            record: Dictionary with data fields
        """
        self.data_records.append(record)

    def save_csv(self) -> Path:
        """
        Save accumulated data to CSV file.

        Column selection/order comes from `config['csv_columns']` (a list of
        keys from `AVAILABLE_CSV_COLUMNS`) if set; unknown/missing keys are
        dropped defensively. Falls back to every known column when
        `csv_columns` is absent/empty, for backward compatibility with
        configs written before this option existed.

        Returns:
            Path to CSV file
        """
        default_columns = [key for key, _, _ in AVAILABLE_CSV_COLUMNS]
        requested_columns = self.config.get('csv_columns') or default_columns

        if not self.data_records:
            # Create empty CSV with just the headers
            df = pd.DataFrame(columns=[c for c in requested_columns if c in default_columns])
        else:
            df = pd.DataFrame(self.data_records)
            columns = [c for c in requested_columns if c in df.columns]
            df = df[columns]

        df.to_csv(self.csv_path, index=False)
        return self.csv_path

    def get_summary_stats(self) -> Dict:
        """
        Get summary statistics of processed data.

        Returns:
            Dictionary with summary statistics
        """
        if not self.data_records:
            return {}

        df = pd.DataFrame(self.data_records)

        summary = {
            'total_images': len(df),
            'successful_segmentations': len(df[df['plant_area_px'] > 0]),
            'mean_plant_area': df['plant_area_px'].mean(),
            'mean_color_r': df['mean_r'].mean(),
            'mean_color_g': df['mean_g'].mean(),
            'mean_color_b': df['mean_b'].mean(),
        }

        if 'color_correction_applied' in df.columns:
            summary['color_corrected'] = df['color_correction_applied'].sum()

        return summary


def create_comparison_image(original: np.ndarray, normalized: np.ndarray,
                           plant: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Create side-by-side comparison image.

    Args:
        original: Original image
        normalized: Normalized image
        plant: Extracted plant image (BGRA)
        mask: Plant mask

    Returns:
        Comparison image with all views
    """
    # Resize images to same height
    h = original.shape[0]

    # Convert plant to same size as original (with white background)
    plant_rgb = cv2.cvtColor(plant, cv2.COLOR_BGRA2BGR)
    plant_resized = cv2.resize(plant_rgb, (original.shape[1], h))

    # Create mask overlay
    mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_overlay = cv2.addWeighted(normalized, 0.6, mask_colored, 0.4, 0)

    # Concatenate horizontally
    comparison = np.hstack([original, normalized, mask_overlay, plant_resized])

    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(comparison, 'Original', (10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(comparison, 'Normalized', (original.shape[1] + 10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(comparison, 'Mask', (2 * original.shape[1] + 10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(comparison, 'Plant', (3 * original.shape[1] + 10, 30), font, 1, (255, 255, 255), 2)

    return comparison


def save_processing_log(log_data: List[Dict], output_folder: Path):
    """
    Save processing log with details for each image.

    Args:
        log_data: List of dictionaries with processing information
        output_folder: Output folder path
    """
    log_path = output_folder / 'processing_log.txt'

    with open(log_path, 'w') as f:
        f.write("Plant Color Analysis - Processing Log\n")
        f.write("=" * 80 + "\n\n")

        for entry in log_data:
            f.write(f"File: {entry.get('filename', 'unknown')}\n")
            f.write(f"Status: {entry.get('status', 'unknown')}\n")

            if 'error' in entry:
                f.write(f"Error: {entry['error']}\n")

            if 'chart_detected' in entry:
                f.write(f"Color chart detected: {entry['chart_detected']}\n")

            if 'plant_area' in entry:
                f.write(f"Plant area: {entry['plant_area']} px\n")

            f.write("-" * 80 + "\n\n")