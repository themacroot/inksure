"""
FastAPI Endpoints for Signature Verification API

Supports two fundamentally different model paradigms:

1. Siamese Networks (/verify-signature endpoint):
   - model_type: "fixed", "fcn", "convnext"
   - Compare test signature against reference signatures using embedding distance
   - Requires: test signature + 1 or more reference signatures
   - Based on SigNet paper

2. DaGAM Classifier (/classify-signature endpoint):
   - Classify ONE signature as genuine/forged
   - Requires: just ONE signature image
   - Based on DaGAM-Trans paper
   - RECOMMENDED for high-value transactions
"""
from fastapi import APIRouter, HTTPException, status, Request
import time
from datetime import datetime
from typing import Optional, Union, Dict, List
import torch
import numpy as np
from loguru import logger

from .schemas import (
    # Siamese verification
    VerificationRequest,
    VerificationResponse,
    VerificationDetails,
    # DaGAM classification
    ClassificationRequest,
    ClassificationResponse,
    # Common
    HealthResponse,
    ErrorResponse
)
from .audit import AuditLogger

# Import from new modular structure
from ..models.siamese import (
    SiameseNetwork,
    SiameseNetworkFCN,
    SiameseNetworkConvNeXt,
    load_siamese_cnn,
    load_siamese_fcn,
    load_siamese_convnext,
)
from ..models.classifier import (
    DaGAMClassifier,
    load_dagam_classifier,
    DaGAMTransPaper,
    load_dagam_paper,
    SimpleSignatureClassifier,
    load_simple_classifier,
)
from ..core.preprocessing.preprocessing_classification import (
    ClassificationPreprocessor,
    DaGAMPreprocessor,
    ResNetPreprocessor,
)
from ..core.preprocessing.preprocessing_verification import (
    VerificationPreprocessor,
    SigNetPreprocessor,
    SigNetCNNPreprocessor,
    SigNetFCNPreprocessor,
    ConvNeXtPreprocessor,
)
from ..core.verification_engine import VerificationEngine
from ..core.debug_visualizer import (
    DebugVisualizer,
    DebugInfo,
    initialize_debug_visualizer,
    get_debug_visualizer
)
from ..config import Settings


# Create router
router = APIRouter(prefix="/api/v1", tags=["signature-verification"])

# Service instances (initialized via initialize_services)
# Support multiple Siamese models loaded simultaneously
_models: Dict[str, Union[SiameseNetwork, SiameseNetworkFCN, SiameseNetworkConvNeXt]] = {}
# Support multiple classifiers: 'dagam' -> DaGAMTransPaper, 'simple' -> SimpleSignatureClassifier
_classifiers: Dict[str, Union[DaGAMTransPaper, DaGAMClassifier, SimpleSignatureClassifier]] = {}
_preprocessors: Dict[str, Union[VerificationPreprocessor, ClassificationPreprocessor]] = {}
_verification_engine: Optional[VerificationEngine] = None
_audit_logger: Optional[AuditLogger] = None
_debug_visualizer: Optional[DebugVisualizer] = None
_settings: Optional[Settings] = None
_device: Optional[torch.device] = None
_default_model_type: str = "fixed"


def initialize_services(settings: Settings):
    """
    Initialize all services with configuration

    Loads available model types:
    - "fixed": Original SigNet (requires resize to target_size)
    - "fcn": Fully Convolutional (any input size, no resizing)
    - "convnext": ConvNeXt-based encoder (modern architecture)
    - "dagam": DaGAM-Trans Siamese wrapper
    - "dagam_classifier": DaGAM binary classifier (paper's intended approach)

    Models can be switched dynamically via request parameter.

    Args:
        settings: Application settings
    """
    global _models, _classifiers, _preprocessors, _verification_engine, _audit_logger, _debug_visualizer, _settings, _device, _default_model_type

    _settings = settings
    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Get default model type from settings
    _default_model_type = getattr(settings.model, 'type', 'fixed')

    logger.info(f"Initializing models on device: {_device}")
    logger.info(f"Default model type: {_default_model_type}")

    # Load FIXED model (Siamese CNN)
    try:
        fixed_weights = settings.model.weights_path
        if Path(fixed_weights).exists():
            _models["fixed"] = load_siamese_cnn(
                weights_path=fixed_weights,
                embedding_dim=settings.model.embedding_dim,
                dropout=settings.model.dropout,
                input_size=settings.model.input_size,
                device=_device
            )
            logger.info(f"✓ Fixed model loaded from: {fixed_weights}")
    except Exception as e:
        logger.warning(f"Could not load fixed model: {e}")

    # Load FCN model (Siamese FCN)
    try:
        fcn_weights = getattr(settings.model, 'fcn_weights_path', 'weights/signet_fcn_256.pth')
        if Path(fcn_weights).exists():
            _models["fcn"] = load_siamese_fcn(
                weights_path=fcn_weights,
                embedding_dim=settings.model.embedding_dim,
                dropout=settings.model.dropout,
                device=_device
            )
            logger.info(f"✓ FCN model loaded from: {fcn_weights}")
    except Exception as e:
        logger.warning(f"Could not load FCN model: {e}")

    # Load ConvNeXt model (Siamese ConvNeXt)
    try:
        convnext_weights = getattr(settings.model, 'convnext_weights_path', 'weights/signet_convnext.pth')
        convnext_size = getattr(settings.model, 'convnext_size', 'signature')
        if Path(convnext_weights).exists():
            _models["convnext"] = load_siamese_convnext(
                weights_path=convnext_weights,
                embedding_dim=settings.model.embedding_dim,
                dropout=settings.model.dropout,
                model_size=convnext_size,
                device=_device
            )
            logger.info(f"✓ ConvNeXt model loaded from: {convnext_weights}")
        else:
            # Initialize without weights if not found
            _models["convnext"] = load_siamese_convnext(
                weights_path=None,
                embedding_dim=settings.model.embedding_dim,
                dropout=settings.model.dropout,
                model_size=convnext_size,
                device=_device
            )
            logger.warning(f"ConvNeXt model initialized without weights (not found: {convnext_weights})")
    except Exception as e:
        logger.warning(f"Could not load ConvNeXt model: {e}")

    # Load SigNet CNN model (alias for fixed, explicit naming)
    try:
        signet_cnn_weights = getattr(settings.model, 'signet_cnn_weights_path', settings.model.weights_path)
        if Path(signet_cnn_weights).exists():
            _models["signet_cnn"] = load_siamese_cnn(
                weights_path=signet_cnn_weights,
                embedding_dim=settings.model.embedding_dim,
                dropout=settings.model.dropout,
                input_size=settings.model.input_size,
                device=_device
            )
            logger.info(f"✓ SigNet CNN model loaded from: {signet_cnn_weights}")
    except Exception as e:
        logger.warning(f"Could not load SigNet CNN model: {e}")

    # Load SigNet FCN model (alias for fcn, explicit naming)
    try:
        signet_fcn_weights = getattr(settings.model, 'signet_fcn_weights_path', getattr(settings.model, 'fcn_weights_path', 'weights/signet_fcn_256.pth'))
        if Path(signet_fcn_weights).exists():
            _models["signet_fcn"] = load_siamese_fcn(
                weights_path=signet_fcn_weights,
                embedding_dim=settings.model.embedding_dim,
                dropout=settings.model.dropout,
                device=_device
            )
            logger.info(f"✓ SigNet FCN model loaded from: {signet_fcn_weights}")
    except Exception as e:
        logger.warning(f"Could not load SigNet FCN model: {e}")

    # NOTE: DaGAM Siamese wrapper REMOVED - it was incorrect architecture
    # DaGAM-Trans is a CLASSIFIER, not a Siamese network!
    # Use dagam_classifier for the paper's intended approach.

    # Load DaGAM Classifier (DaGAMTransPaper - RECOMMENDED)
    try:
        # First try dagam_classifier.pth (trained with train_dagam_classifier.py)
        classifier_weights = getattr(settings.model, 'dagam_classifier_path', 'weights/dagam_classifier.pth')
        dagam_size = getattr(settings.model, 'dagam_size', 'base')

        if Path(classifier_weights).exists():
            _classifiers["dagam"] = load_dagam_paper(
                weights_path=classifier_weights,
                model_size=dagam_size,
                device=_device
            )
            logger.info(f"✓ DaGAM Classifier (DaGAMTransPaper) loaded from: {classifier_weights}")
        else:
            # Fall back to dagam_paper.pth if available
            paper_weights = 'weights/dagam_paper.pth'
            if Path(paper_weights).exists():
                _classifiers["dagam"] = load_dagam_paper(
                    weights_path=paper_weights,
                    model_size=dagam_size,
                    device=_device
                )
                logger.info(f"✓ DaGAM Classifier (DaGAMTransPaper) loaded from: {paper_weights}")
            else:
                logger.warning(f"DaGAM classifier weights not found at {classifier_weights} or {paper_weights}")
                logger.info("  Train with: python train_dagam_classifier.py")
    except Exception as e:
        logger.warning(f"Could not load DaGAM classifier: {e}")

    # Load Simple Classifier (ResNet-18 based - alternative option)
    try:
        simple_weights = 'weights/simple_classifier.pth'
        if Path(simple_weights).exists():
            _classifiers["simple"] = load_simple_classifier(
                weights_path=simple_weights,
                device=_device
            )
            logger.info(f"✓ Simple Classifier (ResNet-18) loaded from: {simple_weights}")
    except Exception as e:
        logger.warning(f"Could not load Simple classifier: {e}")

    # Create preprocessors for each model type
    # Using new modular preprocessors that EXACTLY match training pipelines

    # ==========================================================================
    # VERIFICATION PREPROCESSORS (Siamese networks)
    # ==========================================================================

    # FIXED model preprocessor - SigNet style (155x220, resize enabled)
    _preprocessors["fixed"] = SigNetPreprocessor(
        target_size=settings.preprocessing.target_size,
        resize=True,
        denoise=settings.preprocessing.denoise,
        remove_borders=settings.preprocessing.remove_borders,
    )
    logger.info(f"✓ Fixed preprocessor (SigNet): resize=True, target_size={settings.preprocessing.target_size}")

    # FCN model preprocessor - no resize to preserve original size
    _preprocessors["fcn"] = ConvNeXtPreprocessor(
        target_size=settings.preprocessing.target_size,
        resize=False,  # FCN can handle any size
        denoise=settings.preprocessing.denoise,
        remove_borders=settings.preprocessing.remove_borders,
    )
    logger.info(f"✓ FCN preprocessor: resize=False (preserves original size)")

    # ConvNeXt model preprocessor - no resize
    _preprocessors["convnext"] = ConvNeXtPreprocessor(
        target_size=settings.preprocessing.target_size,
        resize=False,
        denoise=settings.preprocessing.denoise,
        remove_borders=settings.preprocessing.remove_borders,
    )
    logger.info(f"✓ ConvNeXt preprocessor: resize=False (preserves original size)")

    # SigNet CNN preprocessor - fixed size input (155x220)
    _preprocessors["signet_cnn"] = SigNetCNNPreprocessor(
        target_size=settings.preprocessing.target_size,
        denoise=settings.preprocessing.denoise,
        remove_borders=settings.preprocessing.remove_borders,
    )
    logger.info(f"✓ SigNet CNN preprocessor: resize=True, target_size={settings.preprocessing.target_size}")

    # SigNet FCN preprocessor - variable size input (no resize)
    _preprocessors["signet_fcn"] = SigNetFCNPreprocessor(
        denoise=settings.preprocessing.denoise,
        remove_borders=settings.preprocessing.remove_borders,
    )
    logger.info(f"✓ SigNet FCN preprocessor: resize=False (preserves original size)")

    # ==========================================================================
    # CLASSIFICATION PREPROCESSORS (DaGAM, ResNet, etc.)
    # These EXACTLY match training preprocessing from train_dagam_paper.py
    # ==========================================================================

    # DaGAM Classifier preprocessor - MUST match training preprocessing exactly!
    # Uses: inversion (strokes white on black), CLAHE, [-1,1] normalization
    # This uses DaGAMPreprocessor which exactly replicates train_dagam_paper.py
    _preprocessors["dagam_classifier"] = DaGAMPreprocessor(
        target_size=(224, 224),  # Standard transformer input size
        # All other settings use DaGAM defaults that match training:
        # - invert=True (strokes white on black)
        # - use_clahe=True with clipLimit=2.0, tileGridSize=(8, 8)
        # - crop_padding=15 (matches training)
        # - resize_scale_factor=0.85 (matches training)
        # - normalize_range='minusone_one' ([-1, 1] range)
    )
    logger.info(f"✓ DaGAM Classifier preprocessor: DaGAMPreprocessor (EXACTLY matches training)")

    # Simple Classifier preprocessor - ResNet-18 based
    _preprocessors["simple_classifier"] = ResNetPreprocessor(
        target_size=(224, 224),
        # ResNet defaults: no inversion, no CLAHE, [0, 1] range
    )
    logger.info(f"✓ Simple Classifier preprocessor: ResNetPreprocessor (standard preprocessing)")

    # Initialize verification engine
    _verification_engine = VerificationEngine(
        acceptance_threshold=settings.verification.acceptance_threshold,
        rejection_threshold=settings.verification.rejection_threshold,
        manual_review_threshold=settings.verification.manual_review_threshold,
        max_reference_signatures=settings.verification.max_reference_signatures,
        time_decay_factor=settings.verification.time_decay_factor,
        min_confidence=settings.verification.min_confidence_score
    )

    # Initialize audit logger
    _audit_logger = AuditLogger(
        log_dir=str(settings.logging.log_path).rsplit('/', 1)[0] if '/' in settings.logging.log_path else 'logs',
        enable_audit_trail=settings.security.enable_audit_trail
    )

    # Initialize debug visualizer
    _debug_visualizer = initialize_debug_visualizer(
        enabled=settings.debug.enabled,
        output_dir=settings.debug.output_dir,
        save_activations=settings.debug.save_activations,
        save_images=settings.debug.save_images,
        max_channels_to_show=settings.debug.max_channels_to_show,
        log_to_console=settings.debug.log_to_console
    )
    if settings.debug.enabled:
        logger.info(f"✓ Debug visualizer enabled, output: {settings.debug.output_dir}")
    else:
        logger.info("✓ Debug visualizer initialized (disabled)")

    logger.info(f"✓ Loaded Siamese models: {list(_models.keys())}")
    logger.info(f"✓ Loaded Classifiers: {list(_classifiers.keys())}")
    logger.info(f"✓ Default model: {_default_model_type}")


# Need to import Path for file checking
from pathlib import Path


def get_model(model_type: Optional[str] = None) -> Union[SiameseNetwork, SiameseNetworkFCN, SiameseNetworkConvNeXt]:
    """
    Get the Siamese model instance by type

    Args:
        model_type: "fixed", "fcn", "convnext", "signet_cnn", or "signet_fcn". If None, uses default.

    Returns:
        The requested Siamese model

    Note:
        For DaGAM classification, use get_classifier() instead.
        DaGAM is a single-image classifier, not a Siamese network!
    """
    if model_type is None:
        model_type = _default_model_type

    if model_type not in _models:
        available = list(_models.keys())
        # Provide helpful error message
        valid_types = ['fixed', 'fcn', 'convnext', 'signet_cnn', 'signet_fcn']
        classifier_types = ['dagam_classifier']

        error_detail = f"Model type '{model_type}' not available. "
        error_detail += f"Currently loaded Siamese models: {available}. "
        error_detail += f"Valid model types: {valid_types}. "
        error_detail += f"For classification, use: {classifier_types}. "

        if model_type == 'siamese':
            error_detail += "Note: 'siamese' is not a valid model_type. Use 'fixed', 'fcn', 'convnext', 'signet_cnn', or 'signet_fcn' instead."
        elif model_type == 'dagam':
            error_detail += "Note: 'dagam' has been removed. Use 'dagam_classifier' instead."

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_detail
        )

    return _models[model_type]


def get_classifier(classifier_type: str = "dagam") -> Optional[Union[DaGAMTransPaper, DaGAMClassifier, SimpleSignatureClassifier]]:
    """
    Get the classifier instance by type

    Args:
        classifier_type: "dagam" for DaGAMTransPaper, "simple" for SimpleSignatureClassifier.
                        Defaults to "dagam".

    Returns:
        Classifier if loaded, None otherwise
    """
    if classifier_type not in _classifiers:
        # Fall back to dagam if available
        if "dagam" in _classifiers:
            return _classifiers["dagam"]
        # Fall back to simple if dagam not available
        if "simple" in _classifiers:
            return _classifiers["simple"]
        return None
    return _classifiers[classifier_type]


def get_preprocessor(model_type: Optional[str] = None) -> Union[VerificationPreprocessor, ClassificationPreprocessor]:
    """
    Get the preprocessor for the specified model type

    Args:
        model_type: Model type string:
            - "fixed", "fcn", "convnext": Verification preprocessors (Siamese)
            - "dagam_classifier", "simple_classifier": Classification preprocessors
            If None, uses default.

    Returns:
        The appropriate preprocessor matching the model type
    """
    if model_type is None:
        model_type = _default_model_type

    if model_type not in _preprocessors:
        # Fall back to fixed preprocessor
        model_type = "fixed"

    return _preprocessors[model_type]


def get_verification_engine() -> VerificationEngine:
    """Get the verification engine instance"""
    if _verification_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Verification engine not initialized"
        )
    return _verification_engine


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    Returns service status, available models, and configuration
    """
    available = list(_models.keys())
    for clf_name in _classifiers.keys():
        available.append(f"{clf_name}_classifier")

    return HealthResponse(
        status="healthy" if len(_models) > 0 or len(_classifiers) > 0 else "unhealthy",
        model_loaded=len(_models) > 0,
        model_type=_default_model_type,
        available_models=available,
        classifier_loaded=len(_classifiers) > 0,
        resize_enabled=_preprocessors.get(_default_model_type, _preprocessors.get("fixed")).resize if _preprocessors else True,
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )


@router.get("/debug/status")
async def debug_status():
    """
    Get debug visualization status and configuration

    Returns:
        Debug configuration details and recent debug sessions
    """
    if _debug_visualizer is None:
        return {
            "debug_enabled": False,
            "message": "Debug visualizer not initialized"
        }

    # Get list of recent debug sessions
    recent_sessions = []
    if _debug_visualizer.enabled and _debug_visualizer.output_dir.exists():
        sessions = sorted(_debug_visualizer.output_dir.iterdir(), reverse=True)[:10]
        recent_sessions = [
            {
                "session_id": s.name,
                "created": datetime.fromtimestamp(s.stat().st_mtime).isoformat()
            }
            for s in sessions if s.is_dir()
        ]

    return {
        "debug_enabled": _debug_visualizer.enabled,
        "output_dir": str(_debug_visualizer.output_dir),
        "save_activations": _debug_visualizer.save_activations,
        "save_images": _debug_visualizer.save_images,
        "max_channels_to_show": _debug_visualizer.max_channels_to_show,
        "log_to_console": _debug_visualizer.log_to_console,
        "recent_sessions": recent_sessions
    }


@router.post("/debug/enable")
async def enable_debug():
    """
    Enable debug visualization mode

    This will start capturing preprocessing steps, CNN activations,
    and similarity analysis for all subsequent verification requests.
    """
    if _debug_visualizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Debug visualizer not initialized"
        )

    _debug_visualizer.enabled = True
    _debug_visualizer.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Debug visualization mode ENABLED")

    return {
        "status": "enabled",
        "output_dir": str(_debug_visualizer.output_dir),
        "message": "Debug visualization is now enabled. All verification requests will generate debug outputs."
    }


@router.post("/debug/disable")
async def disable_debug():
    """
    Disable debug visualization mode

    Stops capturing debug information for verification requests.
    """
    if _debug_visualizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Debug visualizer not initialized"
        )

    _debug_visualizer.enabled = False
    logger.info("Debug visualization mode DISABLED")

    return {
        "status": "disabled",
        "message": "Debug visualization is now disabled."
    }


@router.post(
    "/verify-signature",
    response_model=VerificationResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse}
    }
)
async def verify_signature(request: VerificationRequest, http_request: Request):
    """
    Verify a signature against reference signatures using Siamese networks

    This endpoint compares a test signature against reference signatures
    using embedding similarity (Euclidean distance / cosine similarity).

    Supported model types:
    - "fixed": Original SigNet, resizes images to 155x220
    - "fcn": Fully Convolutional, preserves original image size - RECOMMENDED
    - "convnext": ConvNeXt-based encoder (modern architecture)

    For single-image classification (no references needed),
    use /classify-signature endpoint instead.

    Process:
    1. Selects model and preprocessor based on model_type
    2. Validates and preprocesses the test signature
    3. Preprocesses all reference signatures
    4. Extracts embeddings and calculates similarity
    5. Makes verification decision based on thresholds
    6. Logs attempt for audit trail
    """
    start_time = time.time()

    # Get model type from request or use default
    model_type = request.model_type if request.model_type else _default_model_type

    # If classifier is requested, inform user to use the correct endpoint
    if model_type == "dagam_classifier":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="For DaGAM classification, use /api/v1/classify-signature endpoint instead. "
                   "It only requires a single signature image, no references needed."
        )

    # Get model and preprocessor for the requested type
    try:
        model = get_model(model_type)
        preprocessor = get_preprocessor(model_type)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid model_type '{model_type}'. Available: {list(_models.keys())}"
        )

    verification_engine = get_verification_engine()

    logger.info(f"Verification request: customer={request.customer_id}, model_type={model_type}, resize={preprocessor.resize}")

    # Initialize debug session if debug mode is enabled
    debug_info = None
    if _debug_visualizer and _debug_visualizer.enabled:
        debug_info = _debug_visualizer.create_debug_session(request.customer_id)
        logger.debug(f"Debug session created: {debug_info.request_id}")

    try:
        # Validate and preprocess new signature
        try:
            preprocessor.validate_image(
                request.new_signature_image,
                max_size_mb=_settings.api.max_image_size_mb if _settings else 5,
                allowed_formats=tuple(_settings.api.allowed_formats) if _settings else ('jpg', 'jpeg', 'png')
            )
            new_sig_tensor = preprocessor.preprocess_to_tensor(
                request.new_signature_image,
                device=_device,
                debug_visualizer=_debug_visualizer,
                debug_info=debug_info,
                signature_type="new"
            )

            # Capture CNN activations for debug
            if debug_info:
                _debug_visualizer.capture_cnn_activations(
                    debug_info, model, new_sig_tensor, "new"
                )
                debug_info.new_signature_shape = tuple(new_sig_tensor.shape)

        except ValueError as e:
            if _audit_logger:
                _audit_logger.log_error(
                    customer_id=request.customer_id,
                    error_type="preprocessing_error",
                    error_message=f"Failed to preprocess new signature: {str(e)}"
                )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid signature image: {str(e)}"
            )

        # Preprocess reference signatures
        reference_tensors = []
        timestamps = []

        for idx, ref_sig in enumerate(request.reference_signatures):
            try:
                preprocessor.validate_image(
                    ref_sig.image_base64,
                    max_size_mb=_settings.api.max_image_size_mb if _settings else 5
                )
                ref_tensor = preprocessor.preprocess_to_tensor(
                    ref_sig.image_base64,
                    device=_device,
                    debug_visualizer=_debug_visualizer,
                    debug_info=debug_info,
                    signature_type=f"reference_{idx}"
                )
                reference_tensors.append(ref_tensor)
                timestamps.append(ref_sig.timestamp)

                # Capture CNN activations for debug
                if debug_info:
                    _debug_visualizer.capture_cnn_activations(
                        debug_info, model, ref_tensor, f"reference_{idx}"
                    )
                    debug_info.reference_shapes.append(tuple(ref_tensor.shape))

            except Exception as e:
                if _audit_logger:
                    _audit_logger.log_error(
                        customer_id=request.customer_id,
                        error_type="preprocessing_error",
                        error_message=f"Failed to preprocess reference {idx}: {str(e)}"
                    )
                # Continue with other references
                continue

        if len(reference_tensors) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid reference signatures provided"
            )

        # Get embedding for new signature
        new_embedding = model.get_embedding(new_sig_tensor)

        # Get embeddings for reference signatures
        reference_embeddings = [model.get_embedding(ref) for ref in reference_tensors]

        # Debug: Log embeddings and analyze similarity
        if debug_info:
            _debug_visualizer.log_embeddings(debug_info, new_embedding, reference_embeddings)
            _debug_visualizer.analyze_similarity(debug_info, new_embedding, reference_embeddings, model)

        # Perform verification
        result = verification_engine.verify(
            model=model,
            new_signature_embedding=new_embedding,
            reference_embeddings=reference_embeddings,
            timestamps=timestamps
        )

        # Debug: Log decision details
        if debug_info:
            _debug_visualizer.log_decision(
                debug_info,
                decision=result.status.value,
                max_similarity=result.max_similarity,
                avg_similarity=result.avg_similarity,
                confidence=result.confidence_score,
                recommendation=result.recommendation,
                thresholds={
                    "acceptance_threshold": verification_engine.acceptance_threshold,
                    "rejection_threshold": verification_engine.rejection_threshold,
                    "manual_review_threshold": verification_engine.manual_review_threshold,
                    "min_confidence": verification_engine.min_confidence
                }
            )

            # Generate debug reports and visualizations
            if _settings and _settings.debug.generate_summary:
                _debug_visualizer.create_summary_visualization(debug_info)
            _debug_visualizer.generate_debug_report(debug_info)

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000
        result.processing_time_ms = round(processing_time, 2)

        # Create response
        response_dict = result.to_dict()
        response_dict['details'] = VerificationDetails(
            individual_scores=result.all_similarities,
            reference_count=len(reference_tensors),
            threshold_used=verification_engine.acceptance_threshold,
            model_used=model_type,
            image_resized=preprocessor.resize
        )

        # Audit logging
        if _audit_logger:
            _audit_logger.log_verification_attempt(
                customer_id=request.customer_id,
                verification_result=response_dict,
                request_metadata=request.metadata
            )

        return VerificationResponse(**response_dict)

    except HTTPException:
        raise
    except Exception as e:
        if _audit_logger:
            _audit_logger.log_error(
                customer_id=request.customer_id,
                error_type="internal_error",
                error_message=str(e)
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Verification failed: {str(e)}"
        )


@router.post(
    "/classify-signature",
    response_model=ClassificationResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse}
    }
)
async def classify_signature(request: ClassificationRequest, http_request: Request):
    """
    Classify a single signature as genuine or forged using DaGAM-Trans or Simple Classifier

    This is the paper's intended approach - NO reference signatures needed!
    The model directly predicts if the signature is genuine or forged.

    Supported classifier types:
    - "dagam": DaGAMTransPaper (transformer with global avg pooling) - RECOMMENDED
    - "simple": SimpleSignatureClassifier (ResNet-18 based)

    RECOMMENDED for high-value transactions.

    Based on: "DaGAM-Trans: Dual graph attention module-based transformer for
              offline signature forgery detection" (2025)
    """
    start_time = time.time()

    # Get classifier type from request (default to dagam)
    classifier_type = request.classifier_type if request.classifier_type else "dagam"

    # Get the appropriate classifier
    classifier = get_classifier(classifier_type)

    # Check if classifier is loaded
    if classifier is None:
        available = list(_classifiers.keys())
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Classifier '{classifier_type}' not loaded. Available: {available}. "
                   f"Train with: python train_dagam_classifier.py"
        )

    # Get the appropriate preprocessor based on classifier type
    if classifier_type == "dagam":
        preprocessor = get_preprocessor("dagam_classifier")
    else:
        preprocessor = get_preprocessor("simple_classifier")

    threshold = request.threshold if request.threshold is not None else 0.5

    logger.info(f"Classification request: customer={request.customer_id}, classifier={classifier_type}, threshold={threshold}")

    try:
        # Preprocess the single signature image
        try:
            # Get settings with safe defaults
            max_size_mb = 5
            allowed_formats = ('jpg', 'jpeg', 'png')
            if _settings is not None and hasattr(_settings, 'api') and _settings.api is not None:
                max_size_mb = getattr(_settings.api, 'max_image_size_mb', 5) or 5
                formats = getattr(_settings.api, 'allowed_formats', None)
                if formats:
                    allowed_formats = tuple(formats)

            preprocessor.validate_image(
                request.signature_image,
                max_size_mb=max_size_mb,
                allowed_formats=allowed_formats
            )
            sig_tensor = preprocessor.preprocess_to_tensor(
                request.signature_image,
                device=_device
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid signature image: {str(e)}"
            )

        # Classify the signature (single image - paper's approach!)
        classifier.eval()

        with torch.no_grad():
            prediction, genuine_prob = classifier.predict(sig_tensor)

            # Validate the outputs are not None
            if genuine_prob is None:
                raise ValueError("Classifier returned None for genuine_prob")

            genuine_prob_value = genuine_prob.item()
            forged_prob_value = 1.0 - genuine_prob_value

            # Ensure values are valid floats
            if not isinstance(genuine_prob_value, (int, float)):
                raise ValueError(f"Invalid genuine_prob_value type: {type(genuine_prob_value)}")

        # Determine classification based on threshold
        is_genuine = genuine_prob_value > threshold
        classification = "genuine" if is_genuine else "forged"
        confidence = genuine_prob_value if is_genuine else forged_prob_value

        # Generate recommendation with safe string formatting
        genuine_pct = f"{genuine_prob_value:.1%}"
        forged_pct = f"{forged_prob_value:.1%}"

        if is_genuine:
            if genuine_prob_value >= 0.9:
                recommendation = f"Signature classified as GENUINE with HIGH confidence ({genuine_pct})."
            elif genuine_prob_value >= 0.7:
                recommendation = f"Signature classified as GENUINE with moderate confidence ({genuine_pct})."
            else:
                recommendation = f"Signature classified as GENUINE but confidence is low ({genuine_pct}). Manual review recommended."
        else:
            if forged_prob_value >= 0.9:
                recommendation = f"Signature classified as FORGED with HIGH confidence ({forged_pct}). Reject transaction."
            elif forged_prob_value >= 0.7:
                recommendation = f"Signature classified as FORGED with moderate confidence ({forged_pct}). Manual review recommended."
            else:
                recommendation = f"Signature classified as FORGED but confidence is low ({forged_pct}). Manual review strongly recommended."

        processing_time = (time.time() - start_time) * 1000

        # Get model size from settings (with proper None handling)
        model_size = "base"
        if _settings is not None and hasattr(_settings, 'model') and _settings.model is not None:
            model_size = getattr(_settings.model, 'dagam_size', 'base') or 'base'

        # Create response
        response = ClassificationResponse(
            classification=classification,
            genuine_probability=round(genuine_prob_value, 4),
            forged_probability=round(forged_prob_value, 4),
            confidence=round(confidence, 4),
            threshold_used=threshold,
            recommendation=recommendation,
            customer_id=request.customer_id,
            timestamp=datetime.now().isoformat(),
            processing_time_ms=round(processing_time, 2),
            classifier_type=classifier_type,
            model_size=model_size
        )

        # Audit logging
        if _audit_logger:
            _audit_logger.log_verification_attempt(
                customer_id=request.customer_id,
                verification_result=response.model_dump(),
                request_metadata=request.metadata
            )

        logger.info(f"Classification result: {classification} (classifier={classifier_type}, genuine={genuine_pct}, threshold={threshold})")

        return response

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_traceback = traceback.format_exc()
        logger.error(f"Classification error traceback:\n{error_traceback}")

        if _audit_logger:
            _audit_logger.log_error(
                customer_id=request.customer_id,
                error_type="classification_error",
                error_message=str(e)
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Classification failed: {str(e)}"
        )


@router.post(
    "/verify-classifier",
    response_model=VerificationResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse}
    },
    deprecated=True
)
async def verify_with_classifier(request: VerificationRequest, http_request: Request):
    """
    DEPRECATED: Use /classify-signature instead for single-image classification.

    This endpoint still requires reference signatures, which is NOT the paper's
    intended approach. It classifies both test and reference signatures separately
    and combines the results.

    For the correct DaGAM-Trans approach (single image classification),
    use the /classify-signature endpoint.
    """
    start_time = time.time()

    # Get dagam classifier
    classifier = get_classifier("dagam")

    # Check if classifier is loaded
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="DaGAM classifier not loaded. Train with: python train_dagam_classifier.py"
        )

    preprocessor = get_preprocessor("dagam_classifier")

    logger.info(f"Classifier verification: customer={request.customer_id}")

    try:
        # Preprocess new signature
        try:
            preprocessor.validate_image(
                request.new_signature_image,
                max_size_mb=_settings.api.max_image_size_mb if _settings else 5,
                allowed_formats=tuple(_settings.api.allowed_formats) if _settings else ('jpg', 'jpeg', 'png')
            )
            new_sig_tensor = preprocessor.preprocess_to_tensor(
                request.new_signature_image,
                device=_device
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid signature image: {str(e)}"
            )

        # Preprocess reference signatures
        reference_tensors = []
        timestamps = []

        for idx, ref_sig in enumerate(request.reference_signatures):
            try:
                preprocessor.validate_image(
                    ref_sig.image_base64,
                    max_size_mb=_settings.api.max_image_size_mb if _settings else 5
                )
                ref_tensor = preprocessor.preprocess_to_tensor(
                    ref_sig.image_base64,
                    device=_device
                )
                reference_tensors.append(ref_tensor)
                timestamps.append(ref_sig.timestamp)
            except Exception as e:
                logger.warning(f"Failed to preprocess reference {idx}: {e}")
                continue

        if len(reference_tensors) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid reference signatures provided"
            )

        # Use classifier to verify (Paper's single-image approach)
        # The DaGAM classifier takes ONE image and predicts genuine/forged
        # For multi-reference verification:
        # 1. Classify test signature - is it genuine?
        # 2. Classify each reference - are they genuine?
        # 3. If test is genuine AND references are genuine -> accept
        classifier.eval()

        with torch.no_grad():
            # Classify test signature
            _, test_genuine_prob = classifier.predict(new_sig_tensor)
            test_prob = test_genuine_prob.item()

            # Classify reference signatures
            ref_probs = []
            for ref_tensor in reference_tensors:
                _, ref_genuine_prob = classifier.predict(ref_tensor)
                ref_probs.append(ref_genuine_prob.item())

            # Average reference probability
            avg_ref_prob = sum(ref_probs) / len(ref_probs) if ref_probs else 0.0

            # Combined confidence: both test and references should be genuine
            # Use minimum of test and average reference probability
            confidence = min(test_prob, avg_ref_prob)

            # Store all probabilities for reporting
            all_probs = [test_prob] + ref_probs

        # Make decision based on thresholds
        verification_engine = get_verification_engine()

        if confidence >= verification_engine.acceptance_threshold:
            status_str = "accepted"
            recommendation = f"Signature classified as genuine (prob={test_prob:.2%}). References also genuine (avg={avg_ref_prob:.2%})."
            requires_review = False
        elif confidence < verification_engine.rejection_threshold:
            status_str = "rejected"
            if test_prob < avg_ref_prob:
                recommendation = f"Test signature classified as forged (prob={test_prob:.2%})."
            else:
                recommendation = f"Reference signatures may be forged (avg prob={avg_ref_prob:.2%})."
            requires_review = False
        else:
            status_str = "manual_review"
            recommendation = f"Classifier confidence ({confidence:.2%}) is borderline. Test={test_prob:.2%}, Refs avg={avg_ref_prob:.2%}."
            requires_review = True

        processing_time = (time.time() - start_time) * 1000

        # Create response
        response = VerificationResponse(
            verification_status=status_str,
            confidence_score=confidence,
            max_similarity=test_prob,  # Test signature's genuine probability
            avg_similarity=avg_ref_prob,  # Average reference probability
            recommendation=recommendation,
            requires_manual_review=requires_review,
            all_similarities=all_probs,  # [test_prob, ref1_prob, ref2_prob, ...]
            timestamp=datetime.now().isoformat(),
            processing_time_ms=round(processing_time, 2),
            details=VerificationDetails(
                individual_scores=all_probs,
                reference_count=len(reference_tensors),
                threshold_used=verification_engine.acceptance_threshold,
                model_used="dagam_classifier",
                image_resized=preprocessor.resize
            )
        )

        # Audit logging
        if _audit_logger:
            _audit_logger.log_verification_attempt(
                customer_id=request.customer_id,
                verification_result=response.model_dump(),
                request_metadata=request.metadata
            )

        logger.info(f"Classifier result: {status_str} (confidence={confidence:.4f}, test={test_prob:.4f}, refs={avg_ref_prob:.4f})")

        return response

    except HTTPException:
        raise
    except Exception as e:
        if _audit_logger:
            _audit_logger.log_error(
                customer_id=request.customer_id,
                error_type="classifier_error",
                error_message=str(e)
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Classifier verification failed: {str(e)}"
        )


