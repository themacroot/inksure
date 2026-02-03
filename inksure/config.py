"""
InkSure Configuration Module
Centralized configuration management using Pydantic Settings
"""
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from typing import Tuple, List, Optional, Literal
from pathlib import Path
import yaml


class ModelConfig(BaseModel):
    """Model architecture configuration"""
    type: Literal["fixed", "fcn", "convnext", "dagam"] = Field(
        default="fixed",
        description="Model type: 'fixed', 'fcn', 'convnext', or 'dagam' (recommended for high-value)"
    )
    input_size: Tuple[int, int] = Field(
        default=(155, 220),
        description="Input image size (height, width) - only for 'fixed' type"
    )
    embedding_dim: int = Field(
        default=128,
        description="Dimension of output embedding vectors"
    )
    dropout: float = Field(
        default=0.3,
        description="Dropout rate for regularization"
    )
    weights_path: str = Field(
        default="weights/signet_trained.pth",
        description="Path to fixed model weights file"
    )
    fcn_weights_path: str = Field(
        default="weights/signet_fcn_trained.pth",
        description="Path to FCN model weights file"
    )
    convnext_weights_path: str = Field(
        default="weights/signet_convnext.pth",
        description="Path to ConvNeXt model weights file"
    )
    dagam_weights_path: str = Field(
        default="weights/signet_dagam.pth",
        description="Path to DaGAM-Trans model weights file"
    )
    convnext_size: Literal["signature", "tiny", "small", "base"] = Field(
        default="signature",
        description="ConvNeXt model size"
    )
    dagam_size: Literal["small", "base", "large"] = Field(
        default="base",
        description="DaGAM-Trans model size"
    )
    dagam_classifier_path: str = Field(
        default="weights/dagam_classifier.pth",
        description="Path to DaGAM binary classifier weights (paper's approach)"
    )


class PreprocessingConfig(BaseModel):
    """Image preprocessing configuration"""
    resize: bool = Field(
        default=True,
        description="Whether to resize images (set False for FCN model)"
    )
    target_size: Tuple[int, int] = Field(
        default=(155, 220),
        description="Target image size (height, width) - only used if resize=True"
    )
    grayscale: bool = Field(
        default=True,
        description="Convert to grayscale"
    )
    normalize: bool = Field(
        default=True,
        description="Normalize pixel values to [0, 1]"
    )
    denoise: bool = Field(
        default=True,
        description="Apply noise reduction"
    )
    binarize: bool = Field(
        default=False,
        description="Apply binarization"
    )
    contrast_enhance: bool = Field(
        default=True,
        description="Apply contrast enhancement"
    )
    remove_borders: bool = Field(
        default=True,
        description="Crop to signature content"
    )
    normalize_background: bool = Field(
        default=True,
        description="Normalize background to pure white (removes scanner grain bias)"
    )


class ForensicConfig(BaseModel):
    """Forensic feature extraction configuration"""
    enabled: bool = Field(
        default=True,
        description="Enable forensic feature extraction"
    )
    weight: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Weight for forensic score in combined verification"
    )
    curvature_threshold: float = Field(
        default=0.5,
        description="Threshold for hesitation detection"
    )
    min_stroke_length: int = Field(
        default=20,
        description="Minimum stroke length to analyze (pixels)"
    )
    detect_indicators: bool = Field(
        default=True,
        description="Enable detailed forgery indicator analysis"
    )


class VerificationConfig(BaseModel):
    """Verification decision thresholds"""
    acceptance_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Minimum similarity for automatic acceptance"
    )
    rejection_threshold: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Maximum similarity for automatic rejection"
    )
    manual_review_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Scores between this and acceptance require manual review"
    )
    max_reference_signatures: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum reference signatures to compare"
    )
    time_decay_factor: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Weight decay factor for older signatures (per month)"
    )
    min_confidence_score: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for acceptance"
    )


class TrainingConfig(BaseModel):
    """Training configuration"""
    epochs: int = Field(default=20, description="Number of training epochs")
    batch_size: int = Field(default=128, description="Batch size for training")
    learning_rate: float = Field(default=1e-4, description="Learning rate")
    weight_decay: float = Field(default=0.0005, description="L2 regularization")
    rho: float = Field(default=0.9, description="RMSprop rho parameter")
    epsilon: float = Field(default=1e-08, description="RMSprop epsilon")
    contrastive_margin: float = Field(default=1.0, description="Contrastive loss margin")
    early_stop_patience: int = Field(default=10, description="Early stopping patience")
    use_amp: bool = Field(default=True, description="Use mixed precision training")
    num_workers: int = Field(default=4, description="Data loader workers")
    random_seed: int = Field(default=1337, description="Random seed for reproducibility")
    train_data_path: str = Field(default="data/signatures/train", description="Training data path")
    val_data_path: str = Field(default="data/signatures/val", description="Validation data path")
    save_path: str = Field(default="weights/signet_trained.pth", description="Model save path")
    log_interval: int = Field(default=10, ge=1, description="Log batch progress every N batches")


class DaGAMClassifierConfig(BaseModel):
    """DaGAM Classifier training configuration (paper's intended approach)"""
    model_size: Literal["small", "base", "large"] = Field(
        default="base",
        description="Model size: small, base, large"
    )
    epochs: int = Field(default=100, description="Number of training epochs")
    batch_size: int = Field(default=64, description="Batch size for training")
    learning_rate: float = Field(default=1e-4, description="Learning rate")
    weight_decay: float = Field(default=1e-4, description="Weight decay for regularization")
    dropout: float = Field(default=0.3, description="Dropout rate")
    early_stop_patience: int = Field(default=20, description="Early stopping patience")
    use_amp: bool = Field(default=True, description="Use mixed precision training")
    num_workers: int = Field(default=4, description="Data loader workers")
    save_path: str = Field(default="weights/dagam_classifier.pth", description="Model save path")
    train_data_path: str = Field(default="data/signatures/train", description="Training data path")
    val_data_path: str = Field(default="data/signatures/val", description="Validation data path")
    num_workers: int = Field(default=4, description="Data loader workers")
    random_seed: int = Field(default=1337, description="Random seed for reproducibility")
    train_data_path: str = Field(default="data/signatures/train", description="Training data path")
    val_data_path: str = Field(default="data/signatures/val", description="Validation data path")
    save_path: str = Field(default="weights/signet_trained.pth", description="Model save path")
    log_interval: int = Field(default=10, ge=1, description="Log batch progress every N batches")


class APIConfig(BaseModel):
    """API configuration"""
    host: str = Field(default="0.0.0.0", description="API host")
    port: int = Field(default=8000, description="API port")
    max_image_size_mb: int = Field(default=5, description="Maximum image size in MB")
    allowed_formats: List[str] = Field(
        default=["jpg", "jpeg", "png"],
        description="Allowed image formats"
    )
    rate_limit_per_minute: int = Field(default=60, description="Rate limit per minute")


class SecurityConfig(BaseModel):
    """Security configuration"""
    enable_audit_trail: bool = Field(default=True, description="Enable audit logging")
    max_verification_attempts: int = Field(default=3, description="Max attempts before lockout")


class DebugConfig(BaseModel):
    """Debug visualization configuration"""
    enabled: bool = Field(
        default=False,
        description="Enable debug visualization (captures preprocessing steps, CNN activations, etc.)"
    )
    output_dir: str = Field(
        default="logs/debug_visualization",
        description="Directory to save debug visualizations"
    )
    save_activations: bool = Field(
        default=True,
        description="Save CNN layer activation visualizations"
    )
    save_images: bool = Field(
        default=True,
        description="Save preprocessing step images"
    )
    max_channels_to_show: int = Field(
        default=16,
        ge=1,
        le=64,
        description="Maximum CNN channels to visualize per layer"
    )
    log_to_console: bool = Field(
        default=True,
        description="Log debug information to console"
    )
    generate_summary: bool = Field(
        default=True,
        description="Generate summary visualization combining all debug info"
    )


class LoggingConfig(BaseModel):
    """Logging configuration"""
    level: str = Field(default="INFO", description="Log level")
    log_path: str = Field(default="logs/inksure.log", description="Log file path")
    rotation: str = Field(default="100 MB", description="Log rotation size")
    retention: str = Field(default="30 days", description="Log retention period")


class Settings(BaseSettings):
    """Main settings class combining all configurations"""
    model: ModelConfig = Field(default_factory=ModelConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    forensic: ForensicConfig = Field(default_factory=ForensicConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    dagam_classifier: DaGAMClassifierConfig = Field(default_factory=DaGAMClassifierConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)

    class Config:
        env_prefix = "INKSURE_"
        env_nested_delimiter = "__"

    @classmethod
    def from_yaml(cls, config_path: str) -> "Settings":
        """Load settings from YAML configuration file"""
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_file, 'r') as f:
            config_dict = yaml.safe_load(f)

        return cls(**config_dict)

    def to_yaml(self, config_path: str) -> None:
        """Save settings to YAML configuration file"""
        config_file = Path(config_path)
        config_file.parent.mkdir(parents=True, exist_ok=True)

        with open(config_file, 'w') as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, indent=2)


# Global settings instance
_settings: Optional[Settings] = None


def get_settings(config_path: Optional[str] = None) -> Settings:
    """
    Get or create settings instance

    Args:
        config_path: Optional path to YAML config file

    Returns:
        Settings instance
    """
    global _settings

    if _settings is None:
        if config_path and Path(config_path).exists():
            _settings = Settings.from_yaml(config_path)
        else:
            _settings = Settings()

    return _settings


def reset_settings() -> None:
    """Reset settings instance (useful for testing)"""
    global _settings
    _settings = None

