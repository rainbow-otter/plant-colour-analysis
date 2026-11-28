"""
Color analysis module
Calculates color statistics for segmented plants
"""
import cv2
import numpy as np
from typing import Tuple, Dict, Optional

class ColorAnalyzer:
    """Analyzes colors from segmented plant regions"""

    def __init__(self):
        """Initialize color analyzer"""
        pass

    def calculate_mean_color(self, img: np.ndarray, mask: np.ndarray)-> Tuple[float, float, float]:
        """Calculate mean color of masked region
        Args:
            img: input image in BGR format
            mask: binary mask of region to analyze
        Returns:
            Tuple of (mean_R, mean_G, mean_B"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        masked_pixels = img_rgb[mask > 0]

        if len(masked_pixels) == 0:
            return (0.0,0.0,0.0)

        mean_r = float(np.mean(masked_pixels[:, 0]))
        mean_g = float(np.mean(masked_pixels[:, 1]))
        mean_b = float(np.mean(masked_pixels[:, 2]))

        return (mean_r, mean_g, mean_b)

    def calculate_median_color(self, img: np.ndarray, mask: np.ndarray)-> Tuple[float, float, float]:
        """Calculate median RGB color of masked region
        Args:
            img: input image in BGR format
            mask: binary mask of region to analyze
        Returns:
            Tuple of (median_R, median_G, median_B)"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        masked_pixels = img_rgb[mask > 0]

        if len(masked_pixels) == 0:
            return (0.0,0.0,0.0)

        median_r = float(np.median(masked_pixels[:, 0]))
        median_g = float(np.median(masked_pixels[:, 1]))
        median_b = float(np.median(masked_pixels[:, 2]))
        return (median_r, median_g, median_b)

    def calculate_std_color(self, img: np.ndarray, mask: np.ndarray)-> Tuple[float, float, float]:
        """Calculate standard deviation of RGB colors in masked region
        Args:
            img: input image in BGR format
            mask: binary mask of region to analyze
        Returns:
            Tuple of (std_R, std_G, std_B)"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        masked_pixels = img_rgb[mask > 0]

        if len(masked_pixels) == 0:
            return (0.0,0.0,0.0)

        std_r = float(np.std(masked_pixels[:, 0]))
        std_g = float(np.std(masked_pixels[:, 1]))
        std_b = float(np.std(masked_pixels[:, 2]))

        return (std_r, std_g, std_b)

    def calculate_color_statistics(self, img: np.ndarray, mask: np.ndarray)-> Dict[str, float]:
        """Calculate comprehensive color statistics
        Args:
            img: input image in BGR format
            mask: binary mask of region to analyze
        Returns:
            Dictionary with color statistics"""
        mean_r, mean_g, mean_b = self.calculate_mean_color(img, mask)
        median_r, median_g, median_b = self.calculate_median_color(img, mask)
        std_r, std_g, std_b = self.calculate_std_color(img, mask)

        area = np.count_nonzero(mask)
        lab_values = self._calculate_lab_statistics(img, mask)
        stats = {
            'mean_r': mean_r,
            'mean_g': mean_g,
            'mean_b': mean_b,
            'median_r': median_r,
            'median_g': median_g,
            'median_b': median_b,
            'std_r': std_r,
            'std_g': std_g,
            'std_b': std_b,
            'area_px': area
        }
        if lab_values:
            stats.update(lab_values)
        return stats

    def _calculate_lab_statistics(self, img: np.ndarray, mask: np.ndarray) -> Optional[Dict[str, float]]:
        try:
            img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            masked_pixels = img_lab[mask > 0]

            if len(masked_pixels) == 0:
                return None

            # Zmieniamy nazwy kluczy na unikalne
            return {
                'mean_l': float(np.mean(masked_pixels[:, 0])),
                'mean_a': float(np.mean(masked_pixels[:, 1])),
                'mean_b_lab': float(np.mean(masked_pixels[:, 2]))  # Zmienione z mean_b na mean_b_lab
            }
        except:
            return None

    def calculate_color_histogram(self, img: np.ndarray, mask: np.ndarray, bins: int = 256) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculate color histogram for masked regions
        Args:
            img: input image in BGR format
            mask: binary mask of region to analyze
            bins: number of histogram bins
        Returns:
            Tuple of (hist_R, hist_G, hist_B)"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        hist_r = cv2.calcHist([img_rgb], [0], mask, [bins], [0, 256])
        hist_g = cv2.calcHist([img_rgb], [1], mask, [bins], [0, 256])
        hist_b = cv2.calcHist([img_rgb], [2], mask, [bins], [0, 256])

        hist_r = hist_r.flatten() / hist_r.sum()
        hist_g = hist_g.flatten() / hist_g.sum()
        hist_b = hist_b.flatten() / hist_b.sum()

        return (hist_r, hist_g, hist_b)

    def rgb_to_hex(self, r: float, g: float, b: float) -> str:
        """Converts RGB values to hex color code
        Args:
            r: red value
            g: green value
            b: blue value
        Returns:
            Hex color code"""
        return f'#{int(r):02x}{int(g):02x}{int(b):02x}'

    def calculate_color_difference(self, color1: Tuple[float, float, float], color2: Tuple[float, float, float]) -> float:
        """Calculate Euclidean distance between two RGB colors
        Args:
            color1: first RGB tuple
            color2: second RGB tuple
        Returns:
            Color difference"""
        return np.sqrt(sum((c1-c2)**2 for c1, c2 in zip(color1, color2)))

    def get_dominant_color(self, img: np.ndarray, mask: np.ndarray, n_clusters: int = 5) -> Tuple[float, float, float]:
        """Get dominant color using K-means clustering
        Args:
            img: input image in BGR format
            mask: binary mask of region to analyze
            n_clusters: number of clusters
        Returns:
            Dominant RGB color"""
        from sklearn.cluster import KMeans
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        masked_pixels = img_rgb[mask > 0]

        if len(masked_pixels) == 0:
            return (0.0, 0.0, 0.0)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(masked_pixels)

        labels = kmeans.labels_
        counts = np.bincount(labels)
        dominant_cluster = np.argmax(counts)

        dominant_color = kmeans.cluster_centers_[dominant_cluster]

        return tuple(float(c) for c in dominant_color)