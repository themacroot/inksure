"""
Debug Visualization Module for Signature Verification
Captures and visualizes the entire verification pipeline for debugging purposes

Features:
- Preprocessing step visualization
- CNN layer activations/convolution outputs
- Embedding comparison visualization
- Similarity score breakdown
- Rejection reason analysis
"""
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from datetime import datetime
import io
import base64
from dataclasses import dataclass, field
from loguru import logger

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for server
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    matplotlib = None
    plt = None
    MATPLOTLIB_AVAILABLE = False
    logger.warning("matplotlib not available, visualization will be limited")


@dataclass
class DebugInfo:
    """Container for debug information from a verification request"""
    request_id: str
    customer_id: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    # Preprocessing info
    preprocessing_steps: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    new_signature_shape: Optional[Tuple[int, ...]] = None
    reference_shapes: List[Tuple[int, ...]] = field(default_factory=list)

    # CNN activations
    new_signature_activations: Dict[str, np.ndarray] = field(default_factory=dict)
    reference_activations: List[Dict[str, np.ndarray]] = field(default_factory=list)

    # Embeddings
    new_embedding: Optional[np.ndarray] = None
    reference_embeddings: List[np.ndarray] = field(default_factory=list)

    # Similarity analysis
    similarity_scores: List[float] = field(default_factory=list)
    weighted_scores: List[float] = field(default_factory=list)
    embedding_distances: List[float] = field(default_factory=list)

    # Decision info
    max_similarity: float = 0.0
    avg_similarity: float = 0.0
    confidence_score: float = 0.0
    decision: str = ""
    recommendation: str = ""

    # Issues/warnings
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # File paths of saved visualizations
    visualization_paths: List[str] = field(default_factory=list)


class DebugVisualizer:
    """
    Visualizer for debugging signature verification pipeline

    Captures intermediate outputs at each stage and generates
    visualizations to help understand verification decisions.
    """

    def __init__(
        self,
        enabled: bool = False,
        output_dir: str = "logs/debug_visualization",
        save_activations: bool = True,
        save_images: bool = True,
        max_channels_to_show: int = 16,
        log_to_console: bool = True
    ):
        """
        Initialize debug visualizer

        Args:
            enabled: Whether debugging is enabled
            output_dir: Directory to save debug outputs
            save_activations: Whether to save CNN activation visualizations
            save_images: Whether to save preprocessing step images
            max_channels_to_show: Maximum CNN channels to visualize per layer
            log_to_console: Whether to log debug info to console
        """
        self.enabled = enabled
        self.output_dir = Path(output_dir)
        self.save_activations = save_activations
        self.save_images = save_images
        self.max_channels_to_show = max_channels_to_show
        self.log_to_console = log_to_console

        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Debug visualizer enabled. Output dir: {self.output_dir}")

    def create_debug_session(self, customer_id: str) -> DebugInfo:
        """Create a new debug info container for a verification request"""
        request_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{customer_id}"
        return DebugInfo(request_id=request_id, customer_id=customer_id)

    def log_preprocessing_step(
        self,
        debug_info: DebugInfo,
        step_name: str,
        image: np.ndarray,
        signature_type: str = "new",  # "new" or "reference_N"
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Log a preprocessing step with the image state"""
        if not self.enabled:
            return

        key = f"{signature_type}_{step_name}"
        debug_info.preprocessing_steps[key] = {
            "shape": image.shape,
            "dtype": str(image.dtype),
            "min": float(np.min(image)),
            "max": float(np.max(image)),
            "mean": float(np.mean(image)),
            "std": float(np.std(image)),
            "metadata": metadata or {}
        }

        if self.log_to_console:
            logger.debug(
                f"Preprocessing [{signature_type}] {step_name}: "
                f"shape={image.shape}, range=[{np.min(image):.3f}, {np.max(image):.3f}]"
            )

        # Save image if enabled
        if self.save_images and MATPLOTLIB_AVAILABLE:
            self._save_preprocessing_image(debug_info, key, image)

    def _save_preprocessing_image(self, debug_info: DebugInfo, key: str, image: np.ndarray):
        """Save a preprocessing step image"""
        session_dir = self.output_dir / debug_info.request_id / "preprocessing"
        session_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(image, cmap='gray')
        ax.set_title(f"{key}\nShape: {image.shape}, Range: [{np.min(image):.3f}, {np.max(image):.3f}]")
        ax.axis('off')

        save_path = session_dir / f"{key}.png"
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)

        debug_info.visualization_paths.append(str(save_path))

    def capture_cnn_activations(
        self,
        debug_info: DebugInfo,
        model: torch.nn.Module,
        tensor: torch.Tensor,
        signature_type: str = "new"  # "new" or "reference_N"
    ) -> Dict[str, np.ndarray]:
        """
        Capture CNN layer activations for debugging

        Args:
            debug_info: Debug info container
            model: The SiameseNetwork or SiameseNetworkFCN model
            tensor: Input tensor (batch, channel, height, width)
            signature_type: Identifier for this signature

        Returns:
            Dictionary of layer name -> activation array
        """
        if not self.enabled:
            return {}

        device = next(model.parameters()).device
        tensor = tensor.to(device)

        encoder = model.encoder
        encoder.eval()

        activations = {}

        with torch.no_grad():
            x = tensor
            activations['input'] = x.cpu().numpy()

            # Check model type by checking for attributes
            is_fcn = hasattr(encoder, 'global_avg_pool')

            if is_fcn:
                activations = self._capture_fcn_activations(encoder, x)
            else:
                activations = self._capture_fixed_activations(encoder, x)

        # Store activations
        if signature_type == "new":
            debug_info.new_signature_activations = activations
        else:
            debug_info.reference_activations.append(activations)

        # Log layer shapes
        if self.log_to_console:
            logger.debug(f"CNN Activations [{signature_type}]:")
            for name, act in activations.items():
                logger.debug(f"  {name}: shape={act.shape}")

        # Save activation visualizations
        if self.save_activations and MATPLOTLIB_AVAILABLE:
            self._save_activation_visualization(debug_info, activations, signature_type)

        return activations

    def _capture_fixed_activations(self, encoder, x: torch.Tensor) -> Dict[str, np.ndarray]:
        """Capture activations for fixed-size model"""
        activations = {'input': x.cpu().numpy()}

        # Conv1 block
        x = encoder.conv1(x)
        activations['conv1_raw'] = x.cpu().numpy()
        x = encoder.bn1(x)
        x = F.relu(x)
        activations['conv1_relu'] = x.cpu().numpy()
        x = encoder.pool1(x)
        activations['conv1_pool'] = x.cpu().numpy()

        # Conv2 block
        x = encoder.pad2(x)
        x = encoder.conv2(x)
        activations['conv2_raw'] = x.cpu().numpy()
        x = encoder.bn2(x)
        x = F.relu(x)
        activations['conv2_relu'] = x.cpu().numpy()
        x = encoder.pool2(x)
        x = encoder.dropout2(x)
        activations['conv2_pool'] = x.cpu().numpy()

        # Conv3 block
        x = encoder.pad3(x)
        x = encoder.conv3(x)
        x = F.relu(x)
        activations['conv3_relu'] = x.cpu().numpy()

        # Conv4 block
        x = encoder.pad4(x)
        x = encoder.conv4(x)
        x = F.relu(x)
        activations['conv4_relu'] = x.cpu().numpy()
        x = encoder.pool4(x)
        x = encoder.dropout4(x)
        activations['conv4_pool'] = x.cpu().numpy()

        # FC layers
        x = x.view(-1, encoder._flatten_size)
        x = F.relu(encoder.fc1(x))
        activations['fc1'] = x.cpu().numpy()
        x = encoder.dropout_fc1(x)
        x = F.relu(encoder.fc2(x))
        x = F.normalize(x, p=2, dim=1)
        activations['embedding'] = x.cpu().numpy()

        return activations

    def _capture_fcn_activations(self, encoder, x: torch.Tensor) -> Dict[str, np.ndarray]:
        """Capture activations for FCN model"""
        activations = {'input': x.cpu().numpy()}

        # Conv1 block
        x = encoder.conv1(x)
        activations['conv1_raw'] = x.cpu().numpy()
        x = encoder.bn1(x)
        x = F.relu(x)
        activations['conv1_relu'] = x.cpu().numpy()
        x = encoder.pool1(x)
        activations['conv1_pool'] = x.cpu().numpy()

        # Conv2 block
        x = encoder.conv2(x)
        activations['conv2_raw'] = x.cpu().numpy()
        x = encoder.bn2(x)
        x = F.relu(x)
        activations['conv2_relu'] = x.cpu().numpy()
        x = encoder.pool2(x)
        x = encoder.dropout2(x)
        activations['conv2_pool'] = x.cpu().numpy()

        # Conv3 block
        x = encoder.conv3(x)
        x = encoder.bn3(x)
        x = F.relu(x)
        activations['conv3_relu'] = x.cpu().numpy()

        # Conv4 block
        x = encoder.conv4(x)
        x = encoder.bn4(x)
        x = F.relu(x)
        activations['conv4_relu'] = x.cpu().numpy()
        x = encoder.pool4(x)
        x = encoder.dropout4(x)
        activations['conv4_pool'] = x.cpu().numpy()

        # Global Average Pooling
        x = encoder.global_avg_pool(x)
        activations['global_avg_pool'] = x.cpu().numpy()

        # FC Conv layers
        x = F.relu(encoder.fc_conv1(x))
        x = encoder.dropout_fc1(x)
        activations['fc_conv1'] = x.cpu().numpy()

        x = F.relu(encoder.fc_conv2(x))
        x = x.view(x.size(0), -1)
        x = F.normalize(x, p=2, dim=1)
        activations['embedding'] = x.cpu().numpy()

        return activations

    def _save_activation_visualization(
        self,
        debug_info: DebugInfo,
        activations: Dict[str, np.ndarray],
        signature_type: str
    ):
        """Save visualization of CNN activations"""
        session_dir = self.output_dir / debug_info.request_id / "activations"
        session_dir.mkdir(parents=True, exist_ok=True)

        # Create overview figure
        conv_layers = [k for k in activations.keys() if 'conv' in k or k == 'input']
        n_layers = len(conv_layers)

        fig, axes = plt.subplots(2, (n_layers + 1) // 2, figsize=(16, 8))
        axes = axes.flatten()

        for i, layer_name in enumerate(conv_layers[:len(axes)]):
            act = activations[layer_name][0]  # First batch item

            if len(act.shape) == 3:  # (C, H, W)
                n_channels = min(act.shape[0], self.max_channels_to_show)
                grid_size = int(np.ceil(np.sqrt(n_channels)))

                # Create channel grid
                h, w = act.shape[1], act.shape[2]
                grid = np.zeros((grid_size * h, grid_size * w))

                for j in range(n_channels):
                    row = j // grid_size
                    col = j % grid_size
                    grid[row*h:(row+1)*h, col*w:(col+1)*w] = act[j]

                axes[i].imshow(grid, cmap='viridis')
            else:
                axes[i].imshow(act, cmap='gray')

            axes[i].set_title(f"{layer_name}\n{act.shape}", fontsize=9)
            axes[i].axis('off')

        for i in range(len(conv_layers), len(axes)):
            axes[i].axis('off')

        plt.suptitle(f"CNN Activations: {signature_type}", fontsize=12, fontweight='bold')
        plt.tight_layout()

        save_path = session_dir / f"activations_{signature_type}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        debug_info.visualization_paths.append(str(save_path))

        # Save embedding visualization
        if 'embedding' in activations:
            self._save_embedding_visualization(
                debug_info, activations['embedding'][0], signature_type, session_dir
            )

    def _save_embedding_visualization(
        self,
        debug_info: DebugInfo,
        embedding: np.ndarray,
        signature_type: str,
        session_dir: Path
    ):
        """Save embedding visualization"""
        fig, ax = plt.subplots(figsize=(12, 4))

        ax.bar(range(len(embedding)), embedding, width=1.0, color='steelblue')
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        ax.set_xlabel("Embedding Dimension")
        ax.set_ylabel("Value")
        ax.set_title(
            f"Embedding: {signature_type}\n"
            f"L2 Norm: {np.linalg.norm(embedding):.4f}, "
            f"Mean: {np.mean(embedding):.4f}, "
            f"Std: {np.std(embedding):.4f}"
        )

        save_path = session_dir / f"embedding_{signature_type}.png"
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)

        debug_info.visualization_paths.append(str(save_path))

    def log_embeddings(
        self,
        debug_info: DebugInfo,
        new_embedding: torch.Tensor,
        reference_embeddings: List[torch.Tensor]
    ):
        """Log embeddings and store for analysis"""
        if not self.enabled:
            return

        debug_info.new_embedding = new_embedding.cpu().numpy()
        debug_info.reference_embeddings = [
            ref.cpu().numpy() for ref in reference_embeddings
        ]

        if self.log_to_console:
            logger.debug(f"New signature embedding: shape={debug_info.new_embedding.shape}")
            logger.debug(f"Reference embeddings: {len(reference_embeddings)} signatures")

    def analyze_similarity(
        self,
        debug_info: DebugInfo,
        new_embedding: torch.Tensor,
        reference_embeddings: List[torch.Tensor],
        model: torch.nn.Module
    ):
        """Analyze and log similarity scores with detailed breakdown"""
        if not self.enabled:
            return

        similarities = []
        distances = []

        for i, ref_emb in enumerate(reference_embeddings):
            # Cosine similarity
            sim = F.cosine_similarity(new_embedding, ref_emb, dim=1).item()
            similarities.append(sim)

            # Euclidean distance
            dist = F.pairwise_distance(new_embedding, ref_emb).item()
            distances.append(dist)

            if self.log_to_console:
                logger.debug(
                    f"Reference {i}: cosine_sim={sim:.4f}, euclidean_dist={dist:.4f}"
                )

        debug_info.similarity_scores = similarities
        debug_info.embedding_distances = distances

        # Analyze issues
        self._analyze_similarity_issues(debug_info, similarities, distances)

        # Save comparison visualization
        if self.save_images and MATPLOTLIB_AVAILABLE:
            self._save_similarity_comparison(debug_info)

    def _analyze_similarity_issues(
        self,
        debug_info: DebugInfo,
        similarities: List[float],
        distances: List[float]
    ):
        """Analyze potential issues with similarity scores"""
        max_sim = max(similarities) if similarities else 0
        avg_sim = np.mean(similarities) if similarities else 0

        # Check for issues
        if max_sim < 0.3:
            debug_info.issues.append(
                f"Very low max similarity ({max_sim:.3f}): "
                "Signature may be from a different person or heavily degraded"
            )

        if max_sim > 0.95 and avg_sim > 0.9:
            debug_info.warnings.append(
                f"Suspiciously high similarity ({max_sim:.3f}): "
                "Check if binarization is enabled (causes false positives)"
            )

        if len(similarities) > 1:
            std = np.std(similarities)
            if std > 0.2:
                debug_info.warnings.append(
                    f"High variance in similarities (std={std:.3f}): "
                    "Reference signatures may be inconsistent"
                )

        # Check embedding distances
        if distances:
            max_dist = max(distances)
            if max_dist > 1.5:
                debug_info.issues.append(
                    f"Large embedding distance ({max_dist:.3f}): "
                    "Signatures are significantly different in feature space"
                )

    def _save_similarity_comparison(self, debug_info: DebugInfo):
        """Save similarity score comparison visualization"""
        session_dir = self.output_dir / debug_info.request_id / "analysis"
        session_dir.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Plot 1: Similarity scores
        if debug_info.similarity_scores:
            x = range(len(debug_info.similarity_scores))
            colors = ['green' if s >= 0.85 else 'orange' if s >= 0.7 else 'red'
                     for s in debug_info.similarity_scores]
            axes[0].bar(x, debug_info.similarity_scores, color=colors)
            axes[0].axhline(y=0.85, color='green', linestyle='--', label='Accept threshold')
            axes[0].axhline(y=0.7, color='orange', linestyle='--', label='Review threshold')
            axes[0].axhline(y=0.6, color='red', linestyle='--', label='Reject threshold')
            axes[0].set_xlabel("Reference Index")
            axes[0].set_ylabel("Cosine Similarity")
            axes[0].set_title("Similarity Scores")
            axes[0].set_ylim(0, 1)
            axes[0].legend()

        # Plot 2: Euclidean distances
        if debug_info.embedding_distances:
            axes[1].bar(range(len(debug_info.embedding_distances)),
                       debug_info.embedding_distances, color='steelblue')
            axes[1].set_xlabel("Reference Index")
            axes[1].set_ylabel("Euclidean Distance")
            axes[1].set_title("Embedding Distances")

        # Plot 3: Embedding comparison heatmap
        if debug_info.new_embedding is not None and debug_info.reference_embeddings:
            # Stack embeddings for visualization
            all_emb = [debug_info.new_embedding[0]] + [r[0] for r in debug_info.reference_embeddings]
            emb_matrix = np.stack(all_emb)

            # Compute similarity matrix
            sim_matrix = np.zeros((len(all_emb), len(all_emb)))
            for i in range(len(all_emb)):
                for j in range(len(all_emb)):
                    sim_matrix[i, j] = np.dot(all_emb[i], all_emb[j])

            im = axes[2].imshow(sim_matrix, cmap='RdYlGn', vmin=0, vmax=1)
            axes[2].set_xlabel("Signature Index")
            axes[2].set_ylabel("Signature Index")
            axes[2].set_title("Pairwise Similarity Matrix\n(0=New, 1+=References)")
            plt.colorbar(im, ax=axes[2])

        plt.suptitle(f"Similarity Analysis: {debug_info.request_id}", fontsize=12, fontweight='bold')
        plt.tight_layout()

        save_path = session_dir / "similarity_analysis.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        debug_info.visualization_paths.append(str(save_path))

    def log_decision(
        self,
        debug_info: DebugInfo,
        decision: str,
        max_similarity: float,
        avg_similarity: float,
        confidence: float,
        recommendation: str,
        thresholds: Dict[str, float]
    ):
        """Log verification decision with analysis"""
        if not self.enabled:
            return

        debug_info.decision = decision
        debug_info.max_similarity = max_similarity
        debug_info.avg_similarity = avg_similarity
        debug_info.confidence_score = confidence
        debug_info.recommendation = recommendation

        if self.log_to_console:
            logger.info("=" * 60)
            logger.info(f"VERIFICATION DECISION: {decision.upper()}")
            logger.info("=" * 60)
            logger.info(f"  Max Similarity: {max_similarity:.4f}")
            logger.info(f"  Avg Similarity: {avg_similarity:.4f}")
            logger.info(f"  Confidence: {confidence:.4f}")
            logger.info(f"  Recommendation: {recommendation}")
            logger.info("-" * 60)
            logger.info("  Thresholds:")
            for name, value in thresholds.items():
                logger.info(f"    {name}: {value}")

        # Explain rejection if applicable
        if decision == "rejected":
            self._explain_rejection(debug_info, max_similarity, thresholds)

    def _explain_rejection(
        self,
        debug_info: DebugInfo,
        max_similarity: float,
        thresholds: Dict[str, float]
    ):
        """Provide detailed explanation for rejection"""
        accept_thresh = thresholds.get('acceptance_threshold', 0.85)
        reject_thresh = thresholds.get('rejection_threshold', 0.6)

        gap = accept_thresh - max_similarity

        reasons = []

        if max_similarity < reject_thresh:
            reasons.append(
                f"Similarity ({max_similarity:.3f}) below rejection threshold ({reject_thresh:.3f}). "
                "This indicates the signature is significantly different from references."
            )
        else:
            reasons.append(
                f"Similarity ({max_similarity:.3f}) below acceptance threshold ({accept_thresh:.3f}) "
                f"by {gap:.3f}."
            )

        # Check for specific patterns
        if debug_info.similarity_scores:
            if all(s < 0.5 for s in debug_info.similarity_scores):
                reasons.append(
                    "All similarity scores are below 0.5, suggesting the signature may be "
                    "from a different person entirely."
                )

            if np.std(debug_info.similarity_scores) > 0.15:
                reasons.append(
                    "High variance in similarity scores suggests inconsistent reference signatures "
                    "or significant variation in the new signature."
                )

        debug_info.issues.extend(reasons)

        if self.log_to_console:
            logger.warning("REJECTION REASONS:")
            for reason in reasons:
                logger.warning(f"  - {reason}")

    def generate_debug_report(self, debug_info: DebugInfo) -> Dict[str, Any]:
        """Generate a comprehensive debug report"""
        if not self.enabled:
            return {}

        report = {
            "request_id": debug_info.request_id,
            "customer_id": debug_info.customer_id,
            "timestamp": debug_info.timestamp,
            "decision": debug_info.decision,
            "scores": {
                "max_similarity": debug_info.max_similarity,
                "avg_similarity": debug_info.avg_similarity,
                "confidence": debug_info.confidence_score,
                "all_similarities": debug_info.similarity_scores,
                "embedding_distances": debug_info.embedding_distances
            },
            "preprocessing": debug_info.preprocessing_steps,
            "issues": debug_info.issues,
            "warnings": debug_info.warnings,
            "visualization_paths": debug_info.visualization_paths,
            "recommendation": debug_info.recommendation
        }

        # Save report to JSON
        session_dir = self.output_dir / debug_info.request_id
        session_dir.mkdir(parents=True, exist_ok=True)

        import json
        report_path = session_dir / "debug_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        if self.log_to_console:
            logger.info(f"Debug report saved to: {report_path}")

        return report

    def create_summary_visualization(self, debug_info: DebugInfo):
        """Create a summary visualization combining all key information"""
        if not self.enabled or not MATPLOTLIB_AVAILABLE:
            return

        session_dir = self.output_dir / debug_info.request_id
        session_dir.mkdir(parents=True, exist_ok=True)

        fig = plt.figure(figsize=(20, 12))

        # Create grid
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

        # Title
        fig.suptitle(
            f"Verification Summary: {debug_info.request_id}\n"
            f"Decision: {debug_info.decision.upper()} | "
            f"Max Similarity: {debug_info.max_similarity:.4f}",
            fontsize=14, fontweight='bold'
        )

        # Plot 1: Input image (if available in activations)
        ax1 = fig.add_subplot(gs[0, 0])
        if 'input' in debug_info.new_signature_activations:
            img = debug_info.new_signature_activations['input'][0, 0]
            ax1.imshow(img, cmap='gray')
            ax1.set_title(f"New Signature\nShape: {img.shape}")
        ax1.axis('off')

        # Plot 2: Reference input (first one)
        ax2 = fig.add_subplot(gs[0, 1])
        if debug_info.reference_activations and 'input' in debug_info.reference_activations[0]:
            img = debug_info.reference_activations[0]['input'][0, 0]
            ax2.imshow(img, cmap='gray')
            ax2.set_title(f"Reference 0\nShape: {img.shape}")
        ax2.axis('off')

        # Plot 3: CNN layer progression (new signature)
        ax3 = fig.add_subplot(gs[0, 2:])
        if debug_info.new_signature_activations:
            layers = ['conv1_pool', 'conv2_pool', 'conv3_relu', 'conv4_pool']
            n_layers = sum(1 for l in layers if l in debug_info.new_signature_activations)

            for i, layer in enumerate(layers):
                if layer in debug_info.new_signature_activations:
                    act = debug_info.new_signature_activations[layer][0, 0]  # First channel
                    # Normalize for display
                    act = (act - act.min()) / (act.max() - act.min() + 1e-8)

                    # Create small subplot
                    ax_sub = fig.add_axes([0.5 + i*0.12, 0.7, 0.1, 0.15])
                    ax_sub.imshow(act, cmap='viridis')
                    ax_sub.set_title(layer, fontsize=8)
                    ax_sub.axis('off')
        ax3.axis('off')
        ax3.set_title("CNN Feature Progression (New Signature)")

        # Plot 4: Embedding comparison
        ax4 = fig.add_subplot(gs[1, :2])
        if debug_info.new_embedding is not None:
            ax4.bar(range(len(debug_info.new_embedding[0])),
                   debug_info.new_embedding[0], alpha=0.7, label='New', color='blue')
            if debug_info.reference_embeddings:
                ax4.bar(range(len(debug_info.reference_embeddings[0][0])),
                       debug_info.reference_embeddings[0][0], alpha=0.5, label='Ref 0', color='green')
            ax4.legend()
            ax4.set_xlabel("Dimension")
            ax4.set_ylabel("Value")
            ax4.set_title("Embedding Comparison")

        # Plot 5: Similarity scores bar chart
        ax5 = fig.add_subplot(gs[1, 2])
        if debug_info.similarity_scores:
            colors = ['green' if s >= 0.85 else 'orange' if s >= 0.7 else 'red'
                     for s in debug_info.similarity_scores]
            ax5.bar(range(len(debug_info.similarity_scores)),
                   debug_info.similarity_scores, color=colors)
            ax5.axhline(y=0.85, color='green', linestyle='--', linewidth=2)
            ax5.axhline(y=0.7, color='orange', linestyle='--', linewidth=2)
            ax5.set_ylim(0, 1)
            ax5.set_xlabel("Reference Index")
            ax5.set_ylabel("Similarity")
            ax5.set_title("Similarity Scores")

        # Plot 6: Decision details
        ax6 = fig.add_subplot(gs[1, 3])
        ax6.axis('off')
        decision_text = (
            f"Decision: {debug_info.decision}\n"
            f"Max Similarity: {debug_info.max_similarity:.4f}\n"
            f"Avg Similarity: {debug_info.avg_similarity:.4f}\n"
            f"Confidence: {debug_info.confidence_score:.4f}\n\n"
            f"Recommendation:\n{debug_info.recommendation}"
        )
        ax6.text(0.1, 0.9, decision_text, transform=ax6.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax6.set_title("Decision Details")

        # Plot 7: Issues and warnings
        ax7 = fig.add_subplot(gs[2, :])
        ax7.axis('off')

        issues_text = "ISSUES:\n"
        for issue in debug_info.issues:
            issues_text += f"  ⚠ {issue}\n"

        warnings_text = "\nWARNINGS:\n"
        for warning in debug_info.warnings:
            warnings_text += f"  ⚡ {warning}\n"

        full_text = issues_text + warnings_text if debug_info.issues or debug_info.warnings else "No issues detected."
        ax7.text(0.02, 0.95, full_text, transform=ax7.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
        ax7.set_title("Analysis & Issues")

        save_path = session_dir / "summary.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        debug_info.visualization_paths.append(str(save_path))
        logger.info(f"Summary visualization saved to: {save_path}")


# Global debug visualizer instance
_debug_visualizer: Optional[DebugVisualizer] = None


def get_debug_visualizer() -> Optional[DebugVisualizer]:
    """Get the global debug visualizer instance"""
    return _debug_visualizer


def initialize_debug_visualizer(
    enabled: bool = False,
    output_dir: str = "logs/debug_visualization",
    **kwargs
) -> DebugVisualizer:
    """Initialize the global debug visualizer"""
    global _debug_visualizer
    _debug_visualizer = DebugVisualizer(
        enabled=enabled,
        output_dir=output_dir,
        **kwargs
    )
    return _debug_visualizer

