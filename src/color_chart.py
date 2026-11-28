"""
Color chart detection and extraction module.

Detects the color reference chart in a photo and extracts the individual
color patches at the grid positions defined in the configuration
(`color_chart.patches`). Nothing about the chart layout is hardcoded here:
which cells hold a patch, what color each one should be, and how it should
be weighted during color correction are all read from config, so the same
code works for any chart layout the user defines (e.g. via the GUI chart
editor).
"""

import math
import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict, Any


class ColorChartDetector:
    """Detects the color reference chart in an image and reads its patches."""

    def __init__(self, config: dict):
        """
        Args:
            config: the `color_chart` section of the app configuration.
                Must contain `grid_rows`, `grid_cols`, `patches`, and a
                `detection` sub-dict with `min_area_percent`,
                `margin_percent`, and `hsv_white` (`s_max` plus `v_min`
                or a `v_sweep` list).
        """
        self.config = config
        self.grid_rows = config['grid_rows']
        self.grid_cols = config['grid_cols']
        self.patches: List[Dict[str, Any]] = config['patches']

        detection = config['detection']
        self.min_area_percent = detection['min_area_percent']
        self.margin_percent = detection['margin_percent']
        self.hsv_white = detection['hsv_white']
        # Brightness thresholds tried in turn when looking for the chart's
        # white card. One fixed threshold can't cope with both a bright
        # background (needs a high v_min to separate it from the card) and an
        # unevenly lit/shadowed card (needs a low one to keep the whole card
        # in one piece), so each is tried and the best-scoring candidate wins.
        # `v_sweep` can be given explicitly; otherwise it is derived from the
        # legacy single `v_min` by stepping down to a floor of 90.
        v_sweep = self.hsv_white.get('v_sweep')
        if not v_sweep:
            v_sweep = list(range(int(self.hsv_white['v_min']), 89, -20))
        self.v_sweep = sorted({int(v) for v in v_sweep}, reverse=True)
        # Inward margin (px) trimmed from each grid cell before averaging its
        # color, so the sample doesn't pick up the border/background between
        # patches. Shared by _read_patch_color and visualize_patch_grid, so
        # the debug drawing always shows exactly what gets sampled.
        self.patch_margin = config.get('patch_margin', 5)

        self._validate_patches()

    def _validate_patches(self):
        """Sanity-check the configured patch layout.

        Raises:
            ValueError: if patches fall outside the grid, labels collide,
                or more than one patch claims the white-reference role.
        """
        seen_labels = set()
        white_ref_count = 0

        for patch in self.patches:
            row, col = patch['row'], patch['col']
            if not (0 <= row < self.grid_rows) or not (0 <= col < self.grid_cols):
                raise ValueError(
                    f"Patch '{patch.get('label')}' at (row={row}, col={col}) "
                    f"is outside the {self.grid_rows}x{self.grid_cols} grid"
                )

            label = patch['label']
            if label in seen_labels:
                raise ValueError(f"Duplicate patch label in config: '{label}'")
            seen_labels.add(label)

            if patch.get('role') == 'white_reference':
                white_ref_count += 1

        if white_ref_count > 1:
            raise ValueError(
                "Multiple patches are marked role='white_reference'; only one is allowed"
            )

    def get_white_reference_label(self) -> Optional[str]:
        """Return the label of the patch used for white-balance, if any."""
        for patch in self.patches:
            if patch.get('role') == 'white_reference':
                return patch['label']
        return None

    # ------------------------------------------------------------------
    # Chart detection
    # ------------------------------------------------------------------

    def detect_chart(self, img: np.ndarray) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """Locate the color chart in a photo.

        The chart is distinguished from white paper backgrounds or plant
        leaves by looking for a bright, rectangular region with unusually
        high internal color variance (a real chart has many different
        colored patches close together; a blank sheet or a leaf does not).

        Args:
            img: full input image, BGR.

        Returns:
            (chart_roi, bbox) where chart_roi is the cropped chart region
            and bbox is (x, y, w, h) in the original image, or None if no
            chart-like region was found.
        """
        candidates = self._find_chart_candidates(img)

        if not candidates:
            return None

        best = max(candidates, key=lambda c: c['score'])
        return self._crop_chart_roi(img, best['bbox'])

    def _build_bright_region_mask(self, img_hsv: np.ndarray, v_min: int) -> np.ndarray:
        """Threshold an HSV image for bright, low-saturation regions (the chart's
        white card) at one brightness threshold, then close the gaps left by
        the colored patches and by shadow/noise.

        The closing kernel scales with the image size (a fixed 5x5 is
        meaningless on a 12 MP photo) but is kept small: a big one welds the
        card to bright objects next to it. Holes inside the card don't need
        closing because only external contours are used.
        """
        lower_white = np.array([0, 0, v_min])
        upper_white = np.array([180, self.hsv_white['s_max'], 255])
        mask = cv2.inRange(img_hsv, lower_white, upper_white)

        k = max(5, int(0.004 * min(img_hsv.shape[:2])) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def _find_chart_candidates(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Find regions that look like the chart: a roughly square (possibly
        rotated) bright card with a moderate share of saturated patch pixels.

        Shape is judged on the convex hull vs. the minimum-area rotated
        rectangle, not on the raw contour vs. an axis-aligned box: the raw
        contour of a shadowed or rotated card is ragged, which used to get a
        perfectly good chart rejected.
        """
        img_height, img_width = img.shape[:2]
        min_area = (img_width * self.min_area_percent / 100) * (img_height * self.min_area_percent / 100)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        saturated = hsv[:, :, 1] > 80
        candidates = []

        # Thresholds are tried from strictest to loosest and the first one that
        # yields a valid candidate wins. Loosening the threshold only ever
        # grows blobs, so a looser pass can produce a bigger, merged blob
        # (card + bright background) that would out-score the real chart.
        for v_min in self.v_sweep:
            if candidates:
                break
            mask = self._build_bright_region_mask(hsv, v_min)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue

                (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
                if min(rw, rh) <= 0:
                    continue
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                rect_fill = hull_area / (rw * rh)
                aspect = max(rw, rh) / min(rw, rh)
                if rect_fill < 0.88 or aspect > 1.35:
                    continue

                # A real chart has many saturated patches inside a bright card;
                # a blank sheet has none, a leaf or a colorful scene has too many.
                x, y, w, h = cv2.boundingRect(contour)
                hull_mask = np.zeros((img_height, img_width), np.uint8)
                cv2.fillConvexPoly(hull_mask, hull, 255)
                sat_fraction = np.count_nonzero(saturated & (hull_mask > 0)) / hull_area
                if not (0.12 < sat_fraction < 0.6):
                    continue

                score = rect_fill * hull_area * (1.0 - abs(aspect - 1.0))
                candidates.append({'bbox': (x, y, w, h), 'score': score,
                                   'v_min': v_min, 'sat_fraction': sat_fraction})

        return candidates

    def _crop_chart_roi(self, img: np.ndarray,
                         bbox: Tuple[int, int, int, int]) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Crop the chart region out of the image, trimming a small margin."""
        img_height, img_width = img.shape[:2]
        x, y, w, h = bbox

        margin_x, margin_y = int(w * self.margin_percent / 100), int(h * self.margin_percent / 100)
        x1, y1 = max(0, x + margin_x), max(0, y + margin_y)
        x2, y2 = min(img_width, x + w - margin_x), min(img_height, y + h - margin_y)

        chart_roi = img[y1:y2, x1:x2]
        return chart_roi, bbox

    # ------------------------------------------------------------------
    # Patch extraction
    # ------------------------------------------------------------------

    def extract_color_patches(self, chart_roi: np.ndarray) -> List[Dict[str, Any]]:
        """Read the mean color at each configured patch position.

        Args:
            chart_roi: cropped chart region (as returned by detect_chart).

        Returns:
            List of dicts, one per configured patch, each with:
                'label': patch label from config
                'row', 'col': grid position
                'measured_rgb': (r, g, b) actually seen in the photo
                'reference_rgb': (r, g, b) expected, from config
                'weight': regression weight for this patch
                'role': optional role string (e.g. 'white_reference')
        """
        regions = self._resolve_patch_sample_regions(chart_roi)

        results = []
        for patch in self.patches:
            region = regions.get((patch['row'], patch['col']))
            if region is None:
                continue
            x1, y1, x2, y2 = region

            mean_bgr = cv2.mean(chart_roi[y1:y2, x1:x2])[:3]
            measured_rgb = (int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0]))

            results.append({
                'label': patch['label'],
                'row': patch['row'],
                'col': patch['col'],
                'measured_rgb': measured_rgb,
                'reference_rgb': tuple(patch['rgb']),
                'weight': patch.get('weight', 1.0),
                'role': patch.get('role'),
            })

        return results

    def _resolve_patch_sample_regions(
            self, chart_roi: np.ndarray) -> Dict[Tuple[int, int], Tuple[int, int, int, int]]:
        """Decide the actual pixel rectangle to sample for each configured patch.

        A real photo is rarely perfectly fronto-parallel and undistorted —
        the chart can be rotated, tilted, or just not perfectly centered in
        the detected bounding box — so dividing the crop evenly into
        `grid_rows x grid_cols` cells and trusting that division doesn't
        reliably land on the true patches; the further from wherever the
        detection happened to be "anchored", the worse the drift.

        Three tiers, best available wins for each patch:
          1. A real, distinct color blob nearby (see `_find_content_blobs`),
             matched to this patch's nominal grid-cell position — the most
             accurate, since it's based on where color actually is.
          2. If no blob was found — typically a patch that doesn't stand out
             in color from the background, e.g. a black patch under glare
             reading nearly as bright/washed-out as the paper around it, or
             a white-reference patch by design — predict its position from
             an affine transform fit to every *other* patch's (nominal ->
             matched) position pair. That transform captures whatever
             rotation/skew/scale the photo actually has, learned from the
             patches that *were* found, so the prediction follows the same
             distortion instead of assuming a perfect grid.
          3. Only if too few patches matched for a transform (<3): the
             plain grid-cell rectangle, same as before this existed.

        `extract_color_patches` and `visualize_patch_grid` both call this,
        so the debug drawing always shows exactly what gets sampled.

        Args:
            chart_roi: cropped chart region (as returned by detect_chart).

        Returns:
            Dict mapping (row, col) -> (x1, y1, x2, y2) in `chart_roi`
            pixel coordinates, one entry per configured patch that resolved
            to a usable region.
        """
        height, width = chart_roi.shape[:2]
        patch_width = width // self.grid_cols
        patch_height = height // self.grid_rows

        blobs = self._find_content_blobs(chart_roi)
        used_blob_ids = set()
        max_match_dist = 0.65 * min(patch_width, patch_height)

        matched_blob_by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for patch in self.patches:
            row, col = patch['row'], patch['col']
            nominal_cx = (col + 0.5) * patch_width
            nominal_cy = (row + 0.5) * patch_height
            blob = self._match_nearest_blob(blobs, used_blob_ids, nominal_cx, nominal_cy, max_match_dist)
            if blob is not None:
                used_blob_ids.add(id(blob))
                matched_blob_by_key[(row, col)] = blob

        transform = self._fit_position_transform(matched_blob_by_key, patch_width, patch_height)

        regions = {}
        for patch in self.patches:
            row, col = patch['row'], patch['col']
            key = (row, col)
            nominal_cx = (col + 0.5) * patch_width
            nominal_cy = (row + 0.5) * patch_height

            blob = matched_blob_by_key.get(key)
            if blob is not None:
                bx, by, bw, bh = blob['bbox']
                shrink = min(3, bw // 4, bh // 4)
                x1, y1, x2, y2 = bx + shrink, by + shrink, bx + bw - shrink, by + bh - shrink
            elif transform is not None:
                px, py = self._apply_transform(transform, nominal_cx, nominal_cy)
                half_w = (patch_width - 2 * self.patch_margin) / 2
                half_h = (patch_height - 2 * self.patch_margin) / 2
                x1, y1 = int(px - half_w), int(py - half_h)
                x2, y2 = int(px + half_w), int(py + half_h)
            else:
                x1 = col * patch_width + self.patch_margin
                y1 = row * patch_height + self.patch_margin
                x2 = (col + 1) * patch_width - self.patch_margin
                y2 = (row + 1) * patch_height - self.patch_margin

            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            regions[(row, col)] = (x1, y1, x2, y2)

        return regions

    def _estimate_paper_lightness(self, lightness: np.ndarray) -> np.ndarray:
        """Per-pixel lightness of the bare paper, so that an uneven
        illumination gradient (shadow across the card) isn't mistaken for a
        dark patch.

        A grayscale closing (dilate, then erode) with a kernel larger than one
        patch "fills in" every patch with the brightness of the paper around
        it. Works on a 1/4-size copy; the result is smoothed and scaled back.
        """
        height, width = lightness.shape
        scale = 0.25
        small = cv2.resize(lightness, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cell = max(width / self.grid_cols, height / self.grid_rows) * scale
        k = max(3, int(cell * 1.5) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
        closed = cv2.GaussianBlur(closed, (0, 0), max(1.0, cell / 3))
        return cv2.resize(closed, (width, height), interpolation=cv2.INTER_LINEAR)

    def _build_content_mask(self, chart_roi: np.ndarray,
                            chroma_threshold: float = 18.0,
                            dark_gap: float = 35.0) -> np.ndarray:
        """Mask of pixels that belong to a patch rather than to the card's paper.

        "Is it colored?" is judged *relative to the paper in this photo*, not
        against fixed saturation/brightness cut-offs: shadowed paper is
        bluish and measures S~40, which a fixed `S > 25` test took for patch
        color, merging the paper with several patches into one giant blob.

        The paper's color is the peak of the (a*, b*) histogram over the
        brighter half of the chart (paper dominates it). A pixel is content
        if its chroma differs from the paper's by more than `chroma_threshold`
        (any colored patch, including pale ones), or if it is darker than the
        paper by more than `dark_gap` lightness levels (black/gray patch).
        The gap is absolute, not a fraction of the paper's lightness: on an
        overexposed photo the "black" patch reads as light gray (L~200 vs
        paper ~247), which a "much darker than paper" ratio would miss.
        """
        lab = cv2.cvtColor(chart_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        lightness, a, b = lab[:, :, 0], lab[:, :, 1] - 128, lab[:, :, 2] - 128

        # `>=`: on a perfectly uniform paper (synthetic images) every pixel
        # equals the median, and a strict `>` would select nothing.
        bright = lightness >= np.percentile(lightness, 50)
        hist, _, _ = np.histogram2d(a[bright], b[bright], bins=[64, 64], range=[[-64, 64], [-64, 64]])
        hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), 1.5)
        i, j = np.unravel_index(hist.argmax(), hist.shape)
        paper_a, paper_b = -64 + (i + 0.5) * 2, -64 + (j + 0.5) * 2
        paper_lightness = self._estimate_paper_lightness(lightness)

        chroma_diff = np.hypot(a - paper_a, b - paper_b)
        mask = ((chroma_diff > chroma_threshold) |
                (lightness < paper_lightness - dark_gap)).astype(np.uint8) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    def _find_content_blobs(self, chart_roi: np.ndarray) -> List[Dict[str, Any]]:
        """Find distinct colored or dark blobs in the chart — candidate real patches,
        as opposed to the plain white/light background or backing card around them.

        Args:
            chart_roi: cropped chart region.

        Returns:
            List of dicts with 'cx', 'cy' (centroid) and 'bbox' (x, y, w, h),
            one per detected blob large enough to plausibly be a patch.
        """
        content_mask = self._build_content_mask(chart_roi)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(content_mask, connectivity=8)

        height, width = chart_roi.shape[:2]
        nominal_patch_area = (width / self.grid_cols) * (height / self.grid_rows)
        min_blob_area = nominal_patch_area * 0.15
        # A blob far bigger than any single patch is several patches (or patches
        # plus paper) merged together; it can't be matched to one patch.
        max_blob_area = nominal_patch_area * 2.0

        blobs = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_blob_area or area > max_blob_area:
                continue
            bbox = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                    stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
            cx, cy = centroids[i]
            blobs.append({'cx': cx, 'cy': cy, 'bbox': bbox, 'area': area})

        return blobs

    def _match_nearest_blob(self, blobs: List[Dict[str, Any]], used_blob_ids: set,
                             nominal_cx: float, nominal_cy: float,
                             max_dist: float) -> Optional[Dict[str, Any]]:
        """Return the not-yet-used blob closest to (nominal_cx, nominal_cy), if
        any is within `max_dist`; otherwise None."""
        best_blob, best_dist = None, max_dist
        for blob in blobs:
            if id(blob) in used_blob_ids:
                continue
            dist = math.hypot(blob['cx'] - nominal_cx, blob['cy'] - nominal_cy)
            if dist < best_dist:
                best_blob, best_dist = blob, dist
        return best_blob

    def _fit_position_transform(self, matched_blob_by_key: Dict[Tuple[int, int], Dict[str, Any]],
                                 patch_width: int, patch_height: int) -> Optional[np.ndarray]:
        """Fit an affine transform from nominal (even-grid) patch centers to where
        they were actually found, using every successfully color-matched patch as
        a calibration point.

        Args:
            matched_blob_by_key: (row, col) -> matched blob, as built by
                `_resolve_patch_sample_regions`.
            patch_width: nominal cell width in `chart_roi` pixels.
            patch_height: nominal cell height in `chart_roi` pixels.

        Returns:
            A 2x3 affine matrix (as returned by `cv2.estimateAffine2D`), or
            None if fewer than 3 patches matched (too few to fit one).
        """
        if len(matched_blob_by_key) < 3:
            return None

        nominal_pts, actual_pts = [], []
        for (row, col), blob in matched_blob_by_key.items():
            nominal_pts.append([(col + 0.5) * patch_width, (row + 0.5) * patch_height])
            actual_pts.append([blob['cx'], blob['cy']])

        nominal_pts = np.array(nominal_pts, dtype=np.float32)
        actual_pts = np.array(actual_pts, dtype=np.float32)
        transform, _ = cv2.estimateAffine2D(nominal_pts, actual_pts)
        return transform

    def _apply_transform(self, transform: np.ndarray, x: float, y: float) -> Tuple[float, float]:
        """Map one (x, y) point through a 2x3 affine transform."""
        px = transform[0, 0] * x + transform[0, 1] * y + transform[0, 2]
        py = transform[1, 0] * x + transform[1, 1] * y + transform[1, 2]
        return px, py

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def visualize_detection(self, img: np.ndarray, bbox: Tuple[int, int, int, int],
                             save_path: Optional[str] = None) -> np.ndarray:
        """Draw the detected chart bounding box on a copy of the image, for debugging.

        Args:
            img: original image.
            bbox: (x, y, w, h) as returned by detect_chart.
            save_path: if given, also write the visualization to this path.

        Returns:
            Copy of img with the chart outlined and labeled.
        """
        vis = img.copy()
        x, y, w, h = bbox

        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(vis, "Color Chart", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if save_path:
            cv2.imwrite(save_path, vis)

        return vis

    def visualize_patch_grid(self, chart_roi: np.ndarray) -> np.ndarray:
        """Draw the nominal grid division and each patch's actual sampled rectangle,
        for debugging bad color reads.

        Yellow lines mark the plain `grid_rows x grid_cols` cell boundaries
        (for reference only). Red rectangles mark the exact region
        `extract_color_patches` averages for each patch — same
        `_resolve_patch_sample_regions` call, so what's drawn is exactly
        what gets sampled: usually a detected color blob's own bounds
        (which can sit off the nominal grid, e.g. if the chart was
        photographed rotated/tilted), falling back to the plain grid cell
        only where no blob was found nearby.

        Args:
            chart_roi: cropped chart region (as returned by detect_chart).

        Returns:
            Copy of chart_roi with the grid and sample rectangles drawn.
        """
        vis = chart_roi.copy()
        height, width = chart_roi.shape[:2]
        patch_width = width // self.grid_cols
        patch_height = height // self.grid_rows

        for col in range(self.grid_cols + 1):
            x = min(col * patch_width, width - 1)
            cv2.line(vis, (x, 0), (x, height - 1), (0, 255, 255), 1)
        for row in range(self.grid_rows + 1):
            y = min(row * patch_height, height - 1)
            cv2.line(vis, (0, y), (width - 1, y), (0, 255, 255), 1)

        regions = self._resolve_patch_sample_regions(chart_roi)
        for patch in self.patches:
            region = regions.get((patch['row'], patch['col']))
            if region is None:
                continue
            x1, y1, x2, y2 = region

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, patch['label'], (x1 + 2, min(y1 + 14, height - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        return vis


def calculate_color_distance(color1: Tuple[int, int, int],
                              color2: Tuple[int, int, int]) -> float:
    """Euclidean distance between two RGB colors.

    Args:
        color1: first RGB tuple.
        color2: second RGB tuple.

    Returns:
        Euclidean distance between the colors.
    """
    return float(np.sqrt(sum((c1 - c2) ** 2 for c1, c2 in zip(color1, color2))))
