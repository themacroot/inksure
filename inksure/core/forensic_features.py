"""
Forensic Feature Extractor for Signature Verification
Based on human forensic document examination heuristics

This module extracts handwriting forensic features that complement deep learning models:
1. Stroke Pressure Variability - Pen pressure consistency
2. Curvature Entropy - Smoothness vs hesitation in curves
3. Micro-wobble Detection - Tremor and hesitation patterns
4. Baseline Drift - Writing line consistency
5. Terminal Stroke Confidence - Entry/exit stroke quality
6. Stroke Width Variance - Pen pressure distribution
7. Velocity Estimation - Speed consistency patterns

These features capture motor-control characteristics that forgers struggle to replicate,
even when the visual appearance is similar.

Usage:
    # Standalone validation
    extractor = ForensicFeatureExtractor()
    features = extractor.extract_features(signature_image)
    score = extractor.get_forensic_confidence(features_genuine, features_test)

    # As model augmentation
    combined_score = 0.7 * model_similarity + 0.3 * forensic_score
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, NamedTuple
from dataclasses import dataclass
import warnings
from loguru import logger

# Lazy imports to avoid dependency issues
_cv2 = None
_ndimage = None
_signal = None
_entropy = None
_skeletonize = None
_thin = None
_label = None
_regionprops = None


def _get_cv2():
    """Lazy load cv2"""
    global _cv2
    if _cv2 is None:
        import cv2
        _cv2 = cv2
    return _cv2


def _get_scipy():
    """Lazy load scipy modules"""
    global _ndimage, _signal, _entropy
    if _ndimage is None:
        from scipy import ndimage, signal
        from scipy.stats import entropy
        _ndimage = ndimage
        _signal = signal
        _entropy = entropy
    return _ndimage, _signal, _entropy


def _get_skimage():
    """Lazy load skimage modules"""
    global _skeletonize, _thin, _label, _regionprops
    if _skeletonize is None:
        from skimage.morphology import skeletonize, thin
        from skimage.measure import label, regionprops
        _skeletonize = skeletonize
        _thin = thin
        _label = label
        _regionprops = regionprops
    return _skeletonize, _thin, _label, _regionprops


@dataclass
class ForensicFeatures:
    """Container for all extracted forensic features"""
    # Stroke characteristics
    stroke_width_variance: float
    stroke_width_mean: float
    stroke_width_std: float

    # Curvature analysis
    curvature_entropy: float
    curvature_mean: float
    curvature_std: float

    # Pressure estimation
    pressure_variance: float
    pressure_transitions: int

    # Hesitation indicators
    hesitation_index: float
    high_curvature_points: int
    total_stroke_length: float

    # Baseline analysis
    baseline_drift: float
    baseline_angle: float

    # Terminal strokes
    terminal_confidence: float
    entry_stroke_quality: float
    exit_stroke_quality: float

    # Velocity estimation
    velocity_variance: float
    acceleration_changes: int

    # Connectivity
    num_connected_components: int
    component_size_variance: float

    # Overall metrics
    smoothness_score: float
    consistency_score: float

    def to_vector(self) -> np.ndarray:
        """Convert features to numpy vector for comparison"""
        return np.array([
            self.stroke_width_variance,
            self.stroke_width_mean,
            self.stroke_width_std,
            self.curvature_entropy,
            self.curvature_mean,
            self.curvature_std,
            self.pressure_variance,
            self.pressure_transitions,
            self.hesitation_index,
            self.high_curvature_points,
            self.total_stroke_length,
            self.baseline_drift,
            self.baseline_angle,
            self.terminal_confidence,
            self.entry_stroke_quality,
            self.exit_stroke_quality,
            self.velocity_variance,
            self.acceleration_changes,
            self.num_connected_components,
            self.component_size_variance,
            self.smoothness_score,
            self.consistency_score
        ])

    @classmethod
    def from_vector(cls, vector: np.ndarray) -> 'ForensicFeatures':
        """Create ForensicFeatures from numpy vector"""
        return cls(
            stroke_width_variance=vector[0],
            stroke_width_mean=vector[1],
            stroke_width_std=vector[2],
            curvature_entropy=vector[3],
            curvature_mean=vector[4],
            curvature_std=vector[5],
            pressure_variance=vector[6],
            pressure_transitions=int(vector[7]),
            hesitation_index=vector[8],
            high_curvature_points=int(vector[9]),
            total_stroke_length=vector[10],
            baseline_drift=vector[11],
            baseline_angle=vector[12],
            terminal_confidence=vector[13],
            entry_stroke_quality=vector[14],
            exit_stroke_quality=vector[15],
            velocity_variance=vector[16],
            acceleration_changes=int(vector[17]),
            num_connected_components=int(vector[18]),
            component_size_variance=vector[19],
            smoothness_score=vector[20],
            consistency_score=vector[21]
        )


class ForensicFeatureExtractor:
    """
    Extracts forensic features from signature images

    Based on document examiner techniques for detecting forgeries through
    motor-control analysis rather than visual similarity.
    """

    def __init__(
        self,
        curvature_threshold: float = 0.5,
        pressure_bins: int = 10,
        min_stroke_length: int = 20,
        debug: bool = False
    ):
        """
        Initialize Forensic Feature Extractor

        Args:
            curvature_threshold: Threshold for high curvature detection
            pressure_bins: Number of bins for pressure histogram
            min_stroke_length: Minimum stroke length to analyze
            debug: Enable debug output
        """
        self.curvature_threshold = curvature_threshold
        self.pressure_bins = pressure_bins
        self.min_stroke_length = min_stroke_length
        self.debug = debug

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for feature extraction

        Args:
            image: Input signature image

        Returns:
            Binary image with signature strokes
        """
        cv2 = _get_cv2()

        # Handle different input formats
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Normalize to 0-255
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

        # Invert if needed (ensure strokes are white)
        if np.mean(image) > 127:
            image = 255 - image

        # Apply Otsu's thresholding
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return binary

    def _extract_skeleton(self, binary: np.ndarray) -> np.ndarray:
        """Extract skeleton (centerline) of signature strokes"""
        skeletonize, _, _, _ = _get_skimage()
        skeleton = skeletonize(binary > 0)
        return skeleton.astype(np.uint8) * 255

    def _compute_distance_transform(self, binary: np.ndarray) -> np.ndarray:
        """Compute distance transform for stroke width estimation"""
        cv2 = _get_cv2()
        dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        return dist_transform

    def _extract_stroke_widths(
        self,
        binary: np.ndarray,
        skeleton: np.ndarray
    ) -> np.ndarray:
        """
        Extract stroke widths along the skeleton

        Uses distance transform to estimate pen pressure at each point
        """
        dist_transform = self._compute_distance_transform(binary)

        # Get width at skeleton points
        skeleton_points = np.where(skeleton > 0)
        if len(skeleton_points[0]) == 0:
            return np.array([1.0])

        widths = dist_transform[skeleton_points] * 2  # Diameter
        return widths[widths > 0]

    def _compute_curvature(self, skeleton: np.ndarray) -> Tuple[np.ndarray, List]:
        """
        Compute curvature along skeleton strokes

        Returns:
            Tuple of (curvature values, list of contour points)
        """
        cv2 = _get_cv2()

        # Find contours in skeleton
        contours, _ = cv2.findContours(
            skeleton, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )

        all_curvatures = []
        all_points = []

        for contour in contours:
            if len(contour) < self.min_stroke_length:
                continue

            points = contour.squeeze()
            if len(points.shape) == 1:
                continue

            # Compute curvature using finite differences
            if len(points) < 5:
                continue

            # Smooth the contour
            kernel_size = min(5, len(points) // 2 * 2 + 1)
            if kernel_size >= 3:
                x = np.convolve(points[:, 0], np.ones(kernel_size)/kernel_size, mode='valid')
                y = np.convolve(points[:, 1], np.ones(kernel_size)/kernel_size, mode='valid')
            else:
                x, y = points[:, 0], points[:, 1]

            if len(x) < 3:
                continue

            # First derivatives
            dx = np.gradient(x)
            dy = np.gradient(y)

            # Second derivatives
            ddx = np.gradient(dx)
            ddy = np.gradient(dy)

            # Curvature formula: |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
            denominator = np.power(dx**2 + dy**2, 1.5)
            denominator[denominator < 1e-6] = 1e-6  # Avoid division by zero

            curvature = np.abs(dx * ddy - dy * ddx) / denominator

            all_curvatures.extend(curvature.tolist())
            all_points.append(points)

        return np.array(all_curvatures) if all_curvatures else np.array([0.0]), all_points

    def _analyze_pressure(self, binary: np.ndarray) -> Tuple[float, int]:
        """
        Analyze pressure patterns through intensity distribution

        Returns:
            Tuple of (pressure variance, number of pressure transitions)
        """
        cv2 = _get_cv2()

        # Use morphological gradient as pressure indicator
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        gradient = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)

        # Compute histogram
        hist, _ = np.histogram(gradient[gradient > 0], bins=self.pressure_bins)

        if len(hist) == 0 or hist.sum() == 0:
            return 0.0, 0

        # Pressure variance
        hist_normalized = hist / hist.sum()
        variance = np.var(hist_normalized)

        # Count pressure transitions (changes in pressure level)
        pressure_profile = gradient.sum(axis=0)
        ndimage, _, _ = _get_scipy()
        pressure_profile = ndimage.gaussian_filter1d(pressure_profile.astype(float), sigma=3)

        # Count zero-crossings of derivative
        derivative = np.diff(pressure_profile)
        transitions = np.sum(np.abs(np.diff(np.sign(derivative))) > 0)

        return variance, int(transitions)

    def _detect_hesitation(
        self,
        curvatures: np.ndarray,
        skeleton: np.ndarray
    ) -> Tuple[float, int, float]:
        """
        Detect hesitation patterns in strokes

        Hesitation indicates where the writer paused or slowed down,
        common in forgeries but rare in natural signatures.

        Returns:
            Tuple of (hesitation index, high curvature points, total stroke length)
        """
        # Count high curvature points (potential hesitation)
        high_curvature_points = np.sum(curvatures > self.curvature_threshold)

        # Total stroke length
        total_length = np.sum(skeleton > 0)

        if total_length == 0:
            return 0.0, 0, 0.0

        # Hesitation index: ratio of high curvature points to total length
        hesitation_index = high_curvature_points / total_length

        return hesitation_index, int(high_curvature_points), float(total_length)

    def _analyze_baseline(self, binary: np.ndarray) -> Tuple[float, float]:
        """
        Analyze baseline drift and angle

        Genuine signatures typically have consistent baseline,
        while forgeries may show drift or inconsistent angle.

        Returns:
            Tuple of (baseline drift, baseline angle in degrees)
        """
        # Find bottom points of each column
        h, w = binary.shape
        baseline_points = []

        for x in range(w):
            col = binary[:, x]
            white_points = np.where(col > 0)[0]
            if len(white_points) > 0:
                baseline_points.append((x, white_points[-1]))  # Bottom point

        if len(baseline_points) < 10:
            return 0.0, 0.0

        baseline_points = np.array(baseline_points)

        # Fit line to baseline
        x = baseline_points[:, 0]
        y = baseline_points[:, 1]

        # Linear regression
        coeffs = np.polyfit(x, y, 1)
        predicted = np.polyval(coeffs, x)

        # Baseline drift: standard deviation from fitted line
        drift = np.std(y - predicted)

        # Baseline angle
        angle = np.degrees(np.arctan(coeffs[0]))

        return float(drift), float(angle)

    def _analyze_terminal_strokes(
        self,
        skeleton: np.ndarray,
        binary: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Analyze entry and exit stroke quality

        Natural signatures have confident, smooth terminal strokes.
        Forgeries often show hesitation at start/end points.

        Returns:
            Tuple of (terminal confidence, entry quality, exit quality)
        """
        cv2 = _get_cv2()

        # Find endpoints in skeleton
        kernel = np.array([[1, 1, 1],
                          [1, 10, 1],
                          [1, 1, 1]], dtype=np.uint8)

        skeleton_binary = (skeleton > 0).astype(np.uint8)
        filtered = cv2.filter2D(skeleton_binary, -1, kernel)

        # Endpoints have value 11 (10 for center + 1 neighbor)
        endpoints = (filtered == 11) & (skeleton_binary > 0)
        endpoint_coords = np.where(endpoints)

        if len(endpoint_coords[0]) == 0:
            return 0.5, 0.5, 0.5

        # Analyze stroke width at endpoints
        dist_transform = self._compute_distance_transform(binary)

        endpoint_widths = []
        for y, x in zip(endpoint_coords[0], endpoint_coords[1]):
            endpoint_widths.append(dist_transform[y, x])

        endpoint_widths = np.array(endpoint_widths)

        # Get average width for comparison
        skeleton_points = np.where(skeleton > 0)
        if len(skeleton_points[0]) > 0:
            avg_width = np.mean(dist_transform[skeleton_points])
        else:
            avg_width = 1.0

        # Terminal confidence: endpoints should have smooth width transition
        # (natural taper vs abrupt end)
        if avg_width > 0:
            width_ratios = endpoint_widths / avg_width
            terminal_confidence = 1.0 - np.std(width_ratios)
        else:
            terminal_confidence = 0.5

        # Separate entry (leftmost) and exit (rightmost) strokes
        if len(endpoint_coords[1]) >= 2:
            sorted_indices = np.argsort(endpoint_coords[1])
            entry_width = endpoint_widths[sorted_indices[0]]
            exit_width = endpoint_widths[sorted_indices[-1]]

            entry_quality = min(entry_width / avg_width, 1.0) if avg_width > 0 else 0.5
            exit_quality = min(exit_width / avg_width, 1.0) if avg_width > 0 else 0.5
        else:
            entry_quality = 0.5
            exit_quality = 0.5

        return (
            float(np.clip(terminal_confidence, 0, 1)),
            float(np.clip(entry_quality, 0, 1)),
            float(np.clip(exit_quality, 0, 1))
        )

    def _estimate_velocity(
        self,
        skeleton: np.ndarray,
        contour_points: List
    ) -> Tuple[float, int]:
        """
        Estimate velocity patterns from stroke characteristics

        Natural signatures have smooth velocity profiles,
        while forgeries often show erratic speed changes.

        Returns:
            Tuple of (velocity variance, acceleration changes)
        """
        if not contour_points:
            return 0.0, 0

        all_velocities = []
        total_acceleration_changes = 0

        for points in contour_points:
            if len(points) < 5:
                continue

            # Estimate velocity from spacing between points
            # (assuming uniform time sampling during capture)
            dx = np.diff(points[:, 0])
            dy = np.diff(points[:, 1])
            velocities = np.sqrt(dx**2 + dy**2)

            all_velocities.extend(velocities.tolist())

            # Acceleration: derivative of velocity
            if len(velocities) > 1:
                acceleration = np.diff(velocities)
                # Count sign changes (acceleration changes)
                sign_changes = np.sum(np.abs(np.diff(np.sign(acceleration))) > 0)
                total_acceleration_changes += sign_changes

        if not all_velocities:
            return 0.0, 0

        velocity_variance = np.var(all_velocities)

        return float(velocity_variance), int(total_acceleration_changes)

    def _analyze_connectivity(self, binary: np.ndarray) -> Tuple[int, float]:
        """
        Analyze connected components

        Natural signatures have consistent component structure.
        Forgeries may have unusual fragmentation or over-connection.

        Returns:
            Tuple of (number of components, size variance)
        """
        _, _, label, regionprops = _get_skimage()

        # Label connected components
        labeled, num_components = label(binary > 0, return_num=True)

        if num_components == 0:
            return 0, 0.0

        # Get component sizes
        props = regionprops(labeled)
        sizes = [prop.area for prop in props]

        size_variance = np.var(sizes) if len(sizes) > 1 else 0.0

        return num_components, float(size_variance)

    def _compute_smoothness(self, curvatures: np.ndarray) -> float:
        """
        Compute overall stroke smoothness

        Smooth strokes indicate confident, practiced writing.
        """
        if len(curvatures) == 0:
            return 0.5

        # Smoothness is inverse of curvature variance
        curvature_var = np.var(curvatures)
        smoothness = 1.0 / (1.0 + curvature_var)

        return float(smoothness)

    def _compute_consistency(
        self,
        stroke_widths: np.ndarray,
        curvatures: np.ndarray
    ) -> float:
        """
        Compute overall writing consistency

        Consistent width and curvature indicate genuine signature.
        """
        if len(stroke_widths) == 0 or len(curvatures) == 0:
            return 0.5

        # Coefficient of variation for both metrics
        width_cv = np.std(stroke_widths) / (np.mean(stroke_widths) + 1e-6)
        curvature_cv = np.std(curvatures) / (np.mean(curvatures) + 1e-6)

        # Lower CV means higher consistency
        consistency = 1.0 / (1.0 + width_cv + curvature_cv)

        return float(np.clip(consistency, 0, 1))

    def extract_features(self, image: np.ndarray) -> ForensicFeatures:
        """
        Extract all forensic features from a signature image

        Args:
            image: Signature image (grayscale or color)

        Returns:
            ForensicFeatures object containing all extracted features
        """
        try:
            # Preprocess
            binary = self._preprocess_image(image)
            skeleton = self._extract_skeleton(binary)

            # Extract stroke widths
            stroke_widths = self._extract_stroke_widths(binary, skeleton)

            # Compute curvature
            curvatures, contour_points = self._compute_curvature(skeleton)

            # Analyze pressure
            pressure_var, pressure_trans = self._analyze_pressure(binary)

            # Detect hesitation
            hesitation_idx, high_curv_pts, stroke_len = self._detect_hesitation(
                curvatures, skeleton
            )

            # Analyze baseline
            baseline_drift, baseline_angle = self._analyze_baseline(binary)

            # Analyze terminal strokes
            terminal_conf, entry_qual, exit_qual = self._analyze_terminal_strokes(
                skeleton, binary
            )

            # Estimate velocity
            velocity_var, accel_changes = self._estimate_velocity(skeleton, contour_points)

            # Analyze connectivity
            num_components, component_var = self._analyze_connectivity(binary)

            # Compute smoothness and consistency
            smoothness = self._compute_smoothness(curvatures)
            consistency = self._compute_consistency(stroke_widths, curvatures)

            # Curvature entropy
            if len(curvatures) > 0:
                hist, _ = np.histogram(curvatures, bins=20, density=True)
                hist = hist + 1e-10  # Avoid log(0)
                _, _, entropy = _get_scipy()
                curv_entropy = entropy(hist)
            else:
                curv_entropy = 0.0

            return ForensicFeatures(
                stroke_width_variance=float(np.var(stroke_widths)),
                stroke_width_mean=float(np.mean(stroke_widths)),
                stroke_width_std=float(np.std(stroke_widths)),
                curvature_entropy=float(curv_entropy),
                curvature_mean=float(np.mean(curvatures)),
                curvature_std=float(np.std(curvatures)),
                pressure_variance=pressure_var,
                pressure_transitions=pressure_trans,
                hesitation_index=hesitation_idx,
                high_curvature_points=high_curv_pts,
                total_stroke_length=stroke_len,
                baseline_drift=baseline_drift,
                baseline_angle=baseline_angle,
                terminal_confidence=terminal_conf,
                entry_stroke_quality=entry_qual,
                exit_stroke_quality=exit_qual,
                velocity_variance=velocity_var,
                acceleration_changes=accel_changes,
                num_connected_components=num_components,
                component_size_variance=component_var,
                smoothness_score=smoothness,
                consistency_score=consistency
            )

        except Exception as e:
            logger.warning(f"Error extracting forensic features: {e}")
            # Return default features on error
            return ForensicFeatures(
                stroke_width_variance=0.0,
                stroke_width_mean=1.0,
                stroke_width_std=0.0,
                curvature_entropy=0.0,
                curvature_mean=0.0,
                curvature_std=0.0,
                pressure_variance=0.0,
                pressure_transitions=0,
                hesitation_index=0.0,
                high_curvature_points=0,
                total_stroke_length=0.0,
                baseline_drift=0.0,
                baseline_angle=0.0,
                terminal_confidence=0.5,
                entry_stroke_quality=0.5,
                exit_stroke_quality=0.5,
                velocity_variance=0.0,
                acceleration_changes=0,
                num_connected_components=1,
                component_size_variance=0.0,
                smoothness_score=0.5,
                consistency_score=0.5
            )

    def compare_features(
        self,
        features1: ForensicFeatures,
        features2: ForensicFeatures
    ) -> float:
        """
        Compare two sets of forensic features

        Args:
            features1: Reference signature features
            features2: Test signature features

        Returns:
            Similarity score (0-1, higher = more similar)
        """
        vec1 = features1.to_vector()
        vec2 = features2.to_vector()

        # Normalize vectors
        vec1_norm = (vec1 - np.mean(vec1)) / (np.std(vec1) + 1e-6)
        vec2_norm = (vec2 - np.mean(vec2)) / (np.std(vec2) + 1e-6)

        # Cosine similarity
        similarity = np.dot(vec1_norm, vec2_norm) / (
            np.linalg.norm(vec1_norm) * np.linalg.norm(vec2_norm) + 1e-6
        )

        # Convert to 0-1 range
        similarity = (similarity + 1) / 2

        return float(np.clip(similarity, 0, 1))

    def get_forensic_confidence(
        self,
        reference_features: ForensicFeatures,
        test_features: ForensicFeatures,
        weights: Optional[Dict[str, float]] = None
    ) -> Tuple[float, Dict[str, float]]:
        """
        Get forensic confidence score with detailed breakdown

        Args:
            reference_features: Features from reference (genuine) signature
            test_features: Features from test signature
            weights: Optional custom weights for each feature category

        Returns:
            Tuple of (overall confidence, breakdown dict)
        """
        if weights is None:
            weights = {
                'stroke_consistency': 0.20,
                'pressure_pattern': 0.15,
                'hesitation': 0.20,
                'baseline': 0.10,
                'terminal_strokes': 0.15,
                'velocity': 0.10,
                'smoothness': 0.10
            }

        breakdown = {}

        # Stroke consistency comparison
        stroke_diff = abs(
            reference_features.stroke_width_variance - test_features.stroke_width_variance
        ) / (reference_features.stroke_width_variance + 1e-6)
        breakdown['stroke_consistency'] = max(0, 1 - stroke_diff)

        # Pressure pattern comparison
        pressure_diff = abs(
            reference_features.pressure_variance - test_features.pressure_variance
        ) / (reference_features.pressure_variance + 1e-6)
        breakdown['pressure_pattern'] = max(0, 1 - pressure_diff)

        # Hesitation comparison (lower is better for genuine)
        hesitation_score = 1 - min(test_features.hesitation_index * 10, 1)
        breakdown['hesitation'] = hesitation_score

        # Baseline comparison
        baseline_diff = abs(
            reference_features.baseline_drift - test_features.baseline_drift
        ) / (reference_features.baseline_drift + 1e-6)
        angle_diff = abs(
            reference_features.baseline_angle - test_features.baseline_angle
        ) / 45  # Normalize by 45 degrees
        breakdown['baseline'] = max(0, 1 - (baseline_diff + angle_diff) / 2)

        # Terminal stroke comparison
        terminal_diff = abs(
            reference_features.terminal_confidence - test_features.terminal_confidence
        )
        breakdown['terminal_strokes'] = 1 - terminal_diff

        # Velocity pattern comparison
        velocity_diff = abs(
            reference_features.velocity_variance - test_features.velocity_variance
        ) / (reference_features.velocity_variance + 1e-6)
        breakdown['velocity'] = max(0, 1 - velocity_diff)

        # Smoothness comparison
        smoothness_diff = abs(
            reference_features.smoothness_score - test_features.smoothness_score
        )
        breakdown['smoothness'] = 1 - smoothness_diff

        # Weighted sum
        overall = sum(weights[k] * breakdown[k] for k in weights)

        return float(np.clip(overall, 0, 1)), breakdown

    def detect_forgery_indicators(
        self,
        features: ForensicFeatures
    ) -> Dict[str, Tuple[bool, str]]:
        """
        Detect specific forgery indicators

        Args:
            features: Extracted forensic features

        Returns:
            Dict mapping indicator name to (detected, reason)
        """
        indicators = {}

        # High hesitation index
        if features.hesitation_index > 0.1:
            indicators['excessive_hesitation'] = (
                True,
                f"Hesitation index {features.hesitation_index:.3f} > 0.1 threshold"
            )
        else:
            indicators['excessive_hesitation'] = (False, "Normal hesitation levels")

        # Low terminal confidence
        if features.terminal_confidence < 0.3:
            indicators['weak_terminals'] = (
                True,
                f"Terminal confidence {features.terminal_confidence:.3f} < 0.3 threshold"
            )
        else:
            indicators['weak_terminals'] = (False, "Normal terminal strokes")

        # High curvature variance (inconsistent curves)
        if features.curvature_std > 1.0:
            indicators['inconsistent_curves'] = (
                True,
                f"Curvature std {features.curvature_std:.3f} > 1.0 threshold"
            )
        else:
            indicators['inconsistent_curves'] = (False, "Consistent curve patterns")

        # Low smoothness
        if features.smoothness_score < 0.3:
            indicators['poor_smoothness'] = (
                True,
                f"Smoothness {features.smoothness_score:.3f} < 0.3 threshold"
            )
        else:
            indicators['poor_smoothness'] = (False, "Smooth stroke patterns")

        # Unusual baseline drift
        if features.baseline_drift > 20:
            indicators['baseline_instability'] = (
                True,
                f"Baseline drift {features.baseline_drift:.1f}px > 20px threshold"
            )
        else:
            indicators['baseline_instability'] = (False, "Stable baseline")

        # Too many connected components (fragmented writing)
        if features.num_connected_components > 20:
            indicators['fragmented_strokes'] = (
                True,
                f"{features.num_connected_components} components > 20 threshold"
            )
        else:
            indicators['fragmented_strokes'] = (False, "Normal stroke connectivity")

        return indicators


class ForensicValidator:
    """
    High-level forensic validation combining multiple signatures

    Use this for enhanced validation with multiple reference signatures.
    """

    def __init__(self, extractor: Optional[ForensicFeatureExtractor] = None):
        self.extractor = extractor or ForensicFeatureExtractor()
        self.reference_features: List[ForensicFeatures] = []

    def add_reference(self, image: np.ndarray) -> None:
        """Add a reference signature"""
        features = self.extractor.extract_features(image)
        self.reference_features.append(features)

    def clear_references(self) -> None:
        """Clear all reference signatures"""
        self.reference_features.clear()

    def validate(
        self,
        test_image: np.ndarray
    ) -> Tuple[float, Dict[str, any]]:
        """
        Validate test signature against references

        Args:
            test_image: Test signature image

        Returns:
            Tuple of (confidence score, detailed results)
        """
        if not self.reference_features:
            logger.warning("No reference signatures added")
            return 0.0, {"error": "No reference signatures"}

        test_features = self.extractor.extract_features(test_image)

        # Compare against all references
        confidences = []
        breakdowns = []

        for ref_features in self.reference_features:
            conf, breakdown = self.extractor.get_forensic_confidence(
                ref_features, test_features
            )
            confidences.append(conf)
            breakdowns.append(breakdown)

        # Use maximum confidence (best match)
        best_idx = np.argmax(confidences)
        best_confidence = confidences[best_idx]

        # Detect forgery indicators
        indicators = self.extractor.detect_forgery_indicators(test_features)
        forgery_flags = sum(1 for detected, _ in indicators.values() if detected)

        # Adjust confidence based on forgery indicators
        indicator_penalty = forgery_flags * 0.05
        adjusted_confidence = max(0, best_confidence - indicator_penalty)

        results = {
            "raw_confidence": best_confidence,
            "adjusted_confidence": adjusted_confidence,
            "best_reference_idx": int(best_idx),
            "all_confidences": confidences,
            "breakdown": breakdowns[best_idx],
            "forgery_indicators": indicators,
            "num_flags": forgery_flags,
            "test_features": test_features
        }

        return adjusted_confidence, results

