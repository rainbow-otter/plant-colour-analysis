"""
Image loader module for plant color analysis.
Handles loading and validation of input images.
"""

import logging
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


class ImageLoader:
    """Handles loading of images from input directory."""

    # Lowercase only — matched case-insensitively in get_image_files() by
    # normalizing each file's own suffix, rather than by listing case
    # variants here and globbing once per variant. That used to double-count
    # every file on Windows: Path.glob() is case-insensitive there, so
    # `*.jpg` and `*.JPG` both matched the same file, adding it twice (this
    # never showed up on macOS/Linux, where glob is case-sensitive and the
    # two patterns don't overlap).
    #
    # PNG is read through the exact same cv2.imread() call as JPEG — OpenCV
    # decodes both into a 3-channel BGR array (an alpha channel, if present,
    # is dropped automatically by the default IMREAD_COLOR flag), so no
    # separate conversion step is needed to support it.
    SUPPORTED_EXTENSIONS = ['.jpg', '.jpeg', '.png']

    def __init__(self, input_folder: str):
        """
        Initialize image loader.

        Args:
            input_folder: Path to folder containing images
        """
        self.input_folder = Path(input_folder)

        if not self.input_folder.exists():
            raise FileNotFoundError(f"Input folder not found: {input_folder}")

    def get_image_files(self) -> List[Path]:
        """
        Get list of all valid image files in input folder.

        Returns:
            List of Path objects for valid image files
        """
        # Each directory entry is checked once, so a file can't be matched
        # twice by two differently-cased extension patterns (see the note
        # on SUPPORTED_EXTENSIONS above).
        image_files = [
            p for p in self.input_folder.iterdir()
            if p.is_file() and p.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]

        # Sort for consistent processing order
        image_files.sort()

        if not image_files:
            logger.info(f"No supported image files found in {self.input_folder}")
        else:
            logger.debug(f"Found {len(image_files)} image files in {self.input_folder}")

        return image_files

    def load_image(self, image_path: Path) -> Optional[Tuple[np.ndarray, str]]:
        """
        Load a single image file.

        Args:
            image_path: Path to image file

        Returns:
            Tuple of (image array in BGR, filename) or None if loading failed
        """
        try:
            img = cv2.imread(str(image_path))

            if img is None:
                logger.warning(f"Could not load image {image_path.name}")
                return None

            # Convert grayscale to BGR if needed
            if len(img.shape) == 2:
                logger.info(f"Converting grayscale image {image_path.name} to BGR")
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            return img, image_path.stem

        except Exception as e:
            logger.warning(f"Error loading {image_path.name}: {e}")
            return None

    def validate_image(self, img: np.ndarray) -> bool:
        """
        Validate that image meets minimum requirements.

        Args:
            img: Image array

        Returns:
            True if image is valid
        """
        if img is None:
            return False

        # Check dimensions
        if len(img.shape) != 3 or img.shape[2] != 3:
            return False

        # Check minimum size (at least 500x500)
        if img.shape[0] < 500 or img.shape[1] < 500:
            return False

        return True

    def get_image_count(self) -> int:
        """
        Get total number of valid images in input folder.

        Returns:
            Number of image files
        """
        return len(self.get_image_files())


def convert_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to RGB.

    Args:
        img_bgr: Image in BGR format (OpenCV default)

    Returns:
        Image in RGB format
    """
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def convert_to_hsv(img_bgr: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to HSV.

    Args:
        img_bgr: Image in BGR format

    Returns:
        Image in HSV format
    """
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)