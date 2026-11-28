#!/usr/bin/env python3
"""
Plant Color Analysis Application
Automated color normalization and plant segmentation from reference chart images.

This module contains the single processing pipeline (`PlantColorAnalyzer`)
used both by the CLI (`main()` below) and by the GUI (`gui.py`). Keeping one
implementation avoids the two from drifting apart, as previously happened
(the GUI had its own copy of the pipeline that masked the chart before
segmentation while the CLI version didn't).
"""
import cv2
import yaml
import argparse
import logging
import sys
from pathlib import Path
from typing import Callable, Optional
from tqdm import tqdm

from src.loader import ImageLoader
from src.color_chart import ColorChartDetector
from src.normalization import ColorNormalizer
from src.segmentation import PlantSegmenter
from src.analysis import ColorAnalyzer
from src.exporter import ResultExporter, save_processing_log
from src.scale import ScaleCalibrator
from src.uncertainty import compute_area_uncertainty


class _CallbackLogHandler(logging.Handler):
    """Forwards stdlib `logging` records from `src.*` modules to a `log_callback`.

    Lets the processing modules log normally (`logging.getLogger(__name__)`)
    while the CLI/GUI keep a single place (`log_callback`) that receives
    every message, instead of modules calling `print` directly.
    """

    def __init__(self, log_callback: Callable[[str], None]):
        super().__init__()
        self._log_callback = log_callback

    def emit(self, record: logging.LogRecord) -> None:
        self._log_callback(self.format(record))


class PlantColorAnalyzer:
    """Main application class for plant color analysis.

    Can be driven from the CLI (loads config from a YAML path) or from the
    GUI (passed an already-loaded, possibly user-edited config dict).
    Progress/errors are reported through `log_callback` instead of `print`
    so the GUI can route them into its own log widget, and processing can
    be interrupted between images via `should_continue`.
    """

    def __init__(self, config_path: str = 'config.yaml',
                 config: Optional[dict] = None,
                 log_callback: Optional[Callable[[str], None]] = None,
                 should_continue: Optional[Callable[[], bool]] = None):
        """
        Args:
            config_path: path to the YAML config file. Ignored if `config`
                is provided directly.
            config: an already-loaded config dict (e.g. built by the GUI
                from user edits). Takes precedence over `config_path`.
            log_callback: called with each log message instead of printing
                directly. Defaults to `print`.
            should_continue: polled between images; return False to stop
                processing early (e.g. user clicked "Stop" in the GUI).
                Defaults to always continuing.
        """
        if config is not None:
            self.config = config
        else:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)

        self._log = log_callback or print
        self._should_continue = should_continue or (lambda: True)
        self._configure_logging()

        self.loader = ImageLoader(self.config['input_folder'])
        self.chart_detector = ColorChartDetector(self.config['color_chart'])
        self.normalizer = ColorNormalizer(self.config['normalization'])
        self.segmenter = PlantSegmenter(self.config['segmentation'])
        self.analyzer = ColorAnalyzer()
        self.exporter = ResultExporter(self.config['output_folder'], self.config['output'])
        self.scale_calibrator = ScaleCalibrator(self.config.get('scale', {}))
        self.chart_size_cm = self.config['color_chart'].get('chart_size_cm', 10.0)

        self.processing_log = []

    def _configure_logging(self):
        """Route `logging` output from every `src.*` module through this instance's `log_callback`.

        Replaces the previous handler each time (rather than accumulating
        one per `PlantColorAnalyzer` instance), since the GUI creates a new
        instance per run.
        """
        src_logger = logging.getLogger('src')
        src_logger.setLevel(logging.INFO)
        src_logger.propagate = False

        handler = _CallbackLogHandler(self._log)
        handler.setFormatter(logging.Formatter('%(message)s'))
        src_logger.handlers = [handler]

    def process_image(self, image_path: Path) -> bool:
        """Run one image through the full pipeline: load, correct, segment, analyze, export.

        Args:
            image_path: path to a single input image.

        Returns:
            True if the image was processed successfully, False otherwise
            (details are recorded in `self.processing_log`).
        """
        log_entry = {'filename': image_path.name, 'status': 'processing'}
        try:
            loaded = self._load_and_validate(image_path, log_entry)
            if loaded is None:
                return False
            img, filename = loaded

            if self.config['output'].get('save_normalized', True):
                self.exporter.save_original_image(img, filename)

            normalized_img, chart_bbox, measured_patches = self._correct_colors(img, filename, log_entry)

            self.exporter.save_normalized_image(normalized_img, filename)

            if self.config['output'].get('debug', False):
                # Segmenting the pre-correction image too (purely for this
                # debug output — plant_area/log_entry always come from the
                # post-correction mask below) makes color correction's
                # effect on segmentation visible side by side.
                self._save_debug_mask(img, chart_bbox, filename, 'mask_before_correction')

            plant_mask, plant_area = self._segment_plant(normalized_img, chart_bbox, filename, log_entry)
            if plant_mask is None:
                return False

            self._export_results(img, normalized_img, plant_mask, plant_area,
                                  measured_patches, chart_bbox, filename, log_entry)

            log_entry['status'] = 'success'
            self.processing_log.append(log_entry)
            return True

        except Exception as e:
            log_entry['status'] = 'failed'
            log_entry['error'] = str(e)
            self.processing_log.append(log_entry)
            self._log(f"Error processing {image_path.name}: {e}")
            return False

    def _load_and_validate(self, image_path: Path, log_entry: dict):
        """Load an image and check it meets minimum requirements.

        Returns:
            (img, filename) tuple, or None if loading/validation failed
            (log_entry is updated accordingly and the failure is recorded).
        """
        result = self.loader.load_image(image_path)
        if result is None:
            log_entry['status'] = 'failed'
            log_entry['error'] = 'Failed to load image'
            self.processing_log.append(log_entry)
            return None
        img, filename = result

        if not self.loader.validate_image(img):
            log_entry['status'] = 'failed'
            log_entry['error'] = 'Image validation failed'
            self.processing_log.append(log_entry)
            return None

        return img, filename

    def _correct_colors(self, img, filename: str, log_entry: dict):
        """Detect the chart (if present) and normalize the image's colors.

        Returns:
            (normalized_img, chart_bbox, measured_patches). `chart_bbox` and
            `measured_patches` are None if no chart was detected.
        """
        chart_result = self.chart_detector.detect_chart(img)
        measured_patches = None
        chart_bbox = None

        if chart_result is not None:
            chart_roi, chart_bbox = chart_result
            measured_patches = self.chart_detector.extract_color_patches(chart_roi)
            log_entry['chart_detected'] = True

            if self.config['output'].get('debug', False):
                chart_vis = self.chart_detector.visualize_detection(img, chart_bbox)
                self.exporter.save_debug_image(chart_vis, filename, 'chart_detected')

                patch_grid_vis = self.chart_detector.visualize_patch_grid(chart_roi)
                self.exporter.save_debug_image(patch_grid_vis, filename, 'chart_patch_grid')
        else:
            log_entry['chart_detected'] = False
            self._log(f"Warning: Color chart not detected in {filename}, using fallback normalization")

        correction_enabled = self.config['normalization'].get('enabled', True)

        if correction_enabled and measured_patches is not None:
            normalized_img, correction_quality = self.normalizer.normalize_image(img, measured_patches)
            log_entry['color_correction_error'] = correction_quality
            if correction_quality is None:
                # Rejected as too unreliable (or the fit raised) — wasn't
                # actually applied, so don't report it as such downstream.
                measured_patches = None
        else:
            normalized_img = img.copy()
            if not correction_enabled:
                measured_patches = None  # not applied, so don't report it as such downstream

        return normalized_img, chart_bbox, measured_patches

    def _prepare_for_segmentation(self, normalized_img, chart_bbox):
        """Build a working copy of the image with the chart and any labels/glare masked out.

        The chart and stickers/labels are visually distinct from plant
        material but can still confuse the segmenter (bright rectangular
        regions, saturated colors), so they're painted black on a *copy*
        used only for finding the plant mask. The final plant image is
        still cropped from the clean, unmasked `normalized_img`.
        """
        img_to_segment = normalized_img.copy()

        if chart_bbox is not None:
            x, y, w, h = chart_bbox
            cv2.rectangle(img_to_segment, (x - 20, y - 20), (x + w + 20, y + h + 20), (0, 0, 0), -1)

        img_to_segment = self.segmenter.mask_artificial_objects(img_to_segment)
        return img_to_segment

    def _segment_plant(self, normalized_img, chart_bbox, filename: str, log_entry: dict):
        """Find the plant mask, guarding against charts/labels and against a too-small result.

        Returns:
            (mask, area) if a large-enough plant was found, otherwise
            (None, area) with the failure recorded in log_entry.
        """
        img_to_segment = self._prepare_for_segmentation(normalized_img, chart_bbox)

        plant_mask = self.segmenter.segment(img_to_segment)
        plant_area = plant_mask.sum() / 255
        log_entry['plant_area'] = int(plant_area)

        if plant_area < self.config['segmentation']['min_area']:
            log_entry['status'] = 'failed'
            log_entry['error'] = f'Plant area too small: {int(plant_area)} px'
            self.processing_log.append(log_entry)
            self._log(f"Warning: Plant not detected or too small in {filename}")
            return None, plant_area

        if self.config['output'].get('debug', False):
            mask_vis = cv2.cvtColor(plant_mask, cv2.COLOR_GRAY2BGR)
            self.exporter.save_debug_image(mask_vis, filename, 'mask_after_correction')

        return plant_mask, plant_area

    def _save_debug_mask(self, img, chart_bbox, filename: str, suffix: str):
        """Segment `img` purely to save a debug visualization — doesn't touch
        plant_area/log_entry, unlike `_segment_plant`.

        Args:
            img: image to segment (BGR) — either the raw or color-corrected version.
            chart_bbox: detected chart bbox, or None.
            filename: base filename to save the debug image under.
            suffix: appended to the saved filename (e.g. 'mask_before_correction').
        """
        img_to_segment = self._prepare_for_segmentation(img, chart_bbox)
        mask = self.segmenter.segment(img_to_segment)
        mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        self.exporter.save_debug_image(mask_vis, filename, suffix)

    def _export_results(self, img, normalized_img, plant_mask, plant_area,
                         measured_patches, chart_bbox, filename: str, log_entry: dict):
        """Extract the plant image, compute color statistics, and record the data row."""
        plant_img, plant_bbox = self.segmenter.extract_plant(normalized_img, plant_mask)
        self.exporter.save_plant_image(plant_img, filename)

        color_stats = self.analyzer.calculate_color_statistics(normalized_img, plant_mask)
        h, w = img.shape[:2]
        color_correction_error = log_entry.get('color_correction_error')

        cm_per_pixel = self.scale_calibrator.compute_cm_per_pixel(chart_bbox, self.chart_size_cm)
        _, _, plant_w_px, plant_h_px = plant_bbox

        data_record = {
            'filename': filename,
            'width_px': w,
            'height_px': h,
            'mean_r': color_stats['mean_r'],
            'mean_g': color_stats['mean_g'],
            'mean_b': color_stats['mean_b'],
            'median_r': color_stats.get('median_r', 0),
            'median_g': color_stats.get('median_g', 0),
            'median_b': color_stats.get('median_b', 0),
            'std_r': color_stats.get('std_r', 0),
            'std_g': color_stats.get('std_g', 0),
            'std_b': color_stats.get('std_b', 0),
            'plant_area_px': int(plant_area),
            'mean_l': color_stats.get('mean_l', 0),
            'mean_a': color_stats.get('mean_a', 0),
            'mean_b_lab': color_stats.get('mean_b_lab', 0),
            'color_correction_applied': measured_patches is not None,
            # None (not 0) when correction wasn't applied — a real fit can
            # legitimately score close to 0, so conflating "not attempted /
            # rejected as unreliable" with "a perfect fit" would be misleading.
            'color_correction_error': color_correction_error,
            'chart_detected': log_entry.get('chart_detected', False),
            'cm_per_pixel': cm_per_pixel,
            'width_cm': w * cm_per_pixel if cm_per_pixel else None,
            'height_cm': h * cm_per_pixel if cm_per_pixel else None,
            'plant_width_cm': plant_w_px * cm_per_pixel if cm_per_pixel else None,
            'plant_height_cm': plant_h_px * cm_per_pixel if cm_per_pixel else None,
            'plant_area_cm2': plant_area * cm_per_pixel ** 2 if cm_per_pixel else None,
        }
        data_record.update(compute_area_uncertainty(
            plant_area, cm_per_pixel, self.chart_size_cm, self.config.get('uncertainty')))
        self.exporter.add_data_record(data_record)

    def run(self):
        """Process every image in the input folder and write out CSV + log."""
        self._log("=" * 80)
        self._log("Plant Color Analysis")
        self._log("=" * 80)
        self._log(f"\nInput folder: {self.config['input_folder']}")
        self._log(f"Output folder: {self.config['output_folder']}\n")

        image_files = self.loader.get_image_files()

        if not image_files:
            self._log("No image files found in input folder")
            return
        self._log(f"Found {len(image_files)} images to process\n")

        success_count = 0

        if self.config['processing'].get('show_progress', True):
            iterator = tqdm(image_files, desc="Processing images", unit="image")
        else:
            iterator = image_files

        for image_path in iterator:
            if not self._should_continue():
                self._log("\nStopped by user")
                break
            if self.process_image(image_path):
                success_count += 1

        self._log("\n" + "=" * 80)
        self._log("Saving results...")

        csv_path = self.exporter.save_csv()
        self._log(f"Data saved to: {csv_path}")

        save_processing_log(self.processing_log, Path(self.config['output_folder']))
        self._log(f"Processing log saved to: {Path(self.config['output_folder']) / 'processing_log.txt'}")

        self._log("\n" + "=" * 80)
        self._log("Processing Summary")
        self._log("=" * 80)
        self._log(f"Total images: {len(image_files)}")
        self._log(f"Successfully processed: {success_count}")
        self._log(f"Failed: {len(image_files) - success_count}")

        summary = self.exporter.get_summary_stats()
        if summary:
            self._log("\nPlant Statistics:")
            self._log(f"    Mean plant area: {summary.get('mean_plant_area', 0):.1f} px")
            self._log(f"    Mean plant color (RGB): ({summary.get('mean_color_r', 0):.1f}, "
                       f"{summary.get('mean_color_g', 0):.1f}, {summary.get('mean_color_b', 0):.1f})")
            if 'color_corrected' in summary:
                self._log(f"    Color corrected images: {summary['color_corrected']}")

        self._log("\n" + "=" * 80)
        self._log("Processing completed")
        self._log("=" * 80)


def main():
    """CLI entry point for the application."""
    parser = argparse.ArgumentParser(
        description='Plant Color Analysis - Automated color normalization and plant segmentation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="""
Examples:
    %(prog)s --config config.yaml
    %(prog)s --input ./photos --output ./results
    %(prog)s --debug
        """
    )
    parser.add_argument('--config', type=str, default='config.yaml',
                         help='Path to configuration file')
    parser.add_argument('--input', type=str,
                         help='Input folder path')
    parser.add_argument('--output', type=str,
                         help='Output folder path')
    parser.add_argument('--debug', action='store_true',
                         help='Enable debug mode (save intermediate images)')
    parser.add_argument('--no-progress', action='store_true',
                         help='Disable progress bar')
    args = parser.parse_args()

    if not Path(args.config).exists():
        print(f"Error: Config file not found: {args.config}")
        print("Please create a config.yaml file or specify a valid path to it")
        sys.exit(1)

    try:
        # CLI overrides are applied to the config dict *before* constructing
        # PlantColorAnalyzer, since its __init__ eagerly builds an ImageLoader
        # from config['input_folder'] — applying --input afterwards would be
        # too late if the config file's own input_folder doesn't exist.
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)

        if args.input:
            config['input_folder'] = args.input
        if args.output:
            config['output_folder'] = args.output
        if args.debug:
            config['output']['debug'] = True
        if args.no_progress:
            config['processing']['show_progress'] = False

        analyzer = PlantColorAnalyzer(config=config)
        analyzer.run()

    except Exception as e:
        print(f"\nFatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
