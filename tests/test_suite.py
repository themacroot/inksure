"""
Unit tests for signature verification system
"""
import pytest
import torch
import numpy as np
from pathlib import Path
import base64
import io
from PIL import Image
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from inksure.core import SiameseNetwork, CNNEncoder, ContrastiveLoss
from inksure.core.preprocessing_verification import SigNetPreprocessor
from inksure.core import VerificationEngine
from inksure.serving.audit_logger import AuditLogger


class TestSiameseModel:
    """Test cases for Siamese Network"""

    def test_cnn_encoder_initialization(self):
        """Test CNN encoder initialization"""
        encoder = CNNEncoder(embedding_dim=128, dropout=0.3)
        assert encoder is not None
        assert encoder.embedding_dim == 128

    def test_cnn_encoder_forward(self):
        """Test CNN encoder forward pass"""
        encoder = CNNEncoder(embedding_dim=128, dropout=0.3)
        encoder.eval()

        # Create dummy input (batch_size=2, channels=1, height=150, width=600)
        x = torch.randn(2, 1, 150, 600)

        with torch.no_grad():
            output = encoder(x)

        # Check output shape
        assert output.shape == (2, 128)

        # Check L2 normalization
        norms = torch.norm(output, p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5)

    def test_siamese_network_forward(self):
        """Test Siamese network forward pass"""
        model = SiameseNetwork(embedding_dim=128, dropout=0.3)
        model.eval()

        # Create dummy inputs
        img1 = torch.randn(2, 1, 150, 600)
        img2 = torch.randn(2, 1, 150, 600)

        with torch.no_grad():
            emb1, emb2, similarity = model(img1, img2)

        # Check shapes
        assert emb1.shape == (2, 128)
        assert emb2.shape == (2, 128)
        assert similarity.shape == (2,)

        # Check similarity range [-1, 1]
        assert torch.all(similarity >= -1.0) and torch.all(similarity <= 1.0)

    def test_contrastive_loss(self):
        """Test contrastive loss calculation"""
        criterion = ContrastiveLoss(margin=1.0)

        # Create dummy embeddings
        emb1 = torch.randn(4, 128)
        emb2 = torch.randn(4, 128)
        labels = torch.tensor([1, 1, 0, 0]).float()

        loss = criterion(emb1, emb2, labels)

        # Check loss is scalar and positive
        assert loss.dim() == 0
        assert loss.item() >= 0


class TestPreprocessing:
    """Test cases for image preprocessing"""

    def create_dummy_image(self, size=(150, 600)):
        """Create a dummy signature image"""
        img = Image.new('L', size, color=255)
        # Draw some lines to simulate signature
        pixels = img.load()
        for i in range(50, 100):
            for j in range(200, 400):
                pixels[j, i] = 0

        # Convert to base64
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        img_base64 = base64.b64encode(buffer.getvalue()).decode()

        return img_base64

    def test_preprocessor_initialization(self):
        """Test preprocessor initialization"""
        preprocessor = SigNetPreprocessor()
        assert preprocessor.target_size == (155, 220)
        assert preprocessor.resize == True

    def test_image_decoding(self):
        """Test base64 image decoding"""
        preprocessor = SigNetPreprocessor()
        img_base64 = self.create_dummy_image()

        img_array = preprocessor.decode_image(img_base64)
        assert isinstance(img_array, np.ndarray)
        assert len(img_array.shape) >= 2

    def test_preprocessing_pipeline(self):
        """Test complete preprocessing pipeline"""
        preprocessor = SigNetPreprocessor(
            target_size=(155, 220),
        )

        img_base64 = self.create_dummy_image()
        processed = preprocessor.preprocess(img_base64)

        # Check output shape
        assert processed.shape == (155, 220)

        # Check normalization
        assert processed.min() >= 0.0
        assert processed.max() <= 1.0

    def test_to_tensor(self):
        """Test conversion to PyTorch tensor"""
        preprocessor = SigNetPreprocessor()
        img_base64 = self.create_dummy_image()

        tensor = preprocessor.preprocess_to_tensor(img_base64)

        # Check tensor properties
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (1, 1, 155, 220)
        assert tensor.dtype == torch.float32


class TestVerificationEngine:
    """Test cases for verification engine"""

    def test_engine_initialization(self):
        """Test verification engine initialization"""
        engine = VerificationEngine(
            similarity_threshold=0.85,
            manual_review_threshold=0.70
        )
        assert engine.similarity_threshold == 0.85
        assert engine.manual_review_threshold == 0.70

    def test_age_weight_calculation(self):
        """Test time decay weight calculation"""
        engine = VerificationEngine(time_decay_factor=0.95)

        # Test recent signature (should be close to 1.0)
        from datetime import datetime, timedelta
        recent_time = datetime.now().isoformat()
        weight = engine.calculate_age_weight(recent_time)
        assert weight >= 0.95

        # Test old signature (6 months ago)
        old_time = (datetime.now() - timedelta(days=180)).isoformat()
        weight = engine.calculate_age_weight(old_time)
        assert weight < 0.95

    def test_verification_decision(self):
        """Test verification decision making"""
        engine = VerificationEngine(
            similarity_threshold=0.85,
            manual_review_threshold=0.70
        )

        # Test accepted case
        similarities = [0.88, 0.86, 0.84]
        weighted = [0.88, 0.86, 0.84]
        result = engine.make_decision(similarities, weighted)
        assert result.status == "accepted"
        assert result.requires_manual_review == False

        # Test manual review case
        similarities = [0.75, 0.72, 0.70]
        weighted = [0.75, 0.72, 0.70]
        result = engine.make_decision(similarities, weighted)
        assert result.status == "manual_review"
        assert result.requires_manual_review == True

        # Test rejected case
        similarities = [0.65, 0.60, 0.55]
        weighted = [0.65, 0.60, 0.55]
        result = engine.make_decision(similarities, weighted)
        assert result.status == "rejected"
        assert result.requires_manual_review == False


class TestAuditLogger:
    """Test cases for audit logging"""

    def test_logger_initialization(self, tmp_path):
        """Test audit logger initialization"""
        log_dir = tmp_path / "logs"
        logger = AuditLogger(log_dir=str(log_dir), enable_audit_trail=True)
        assert logger.log_dir.exists()

    def test_log_verification_attempt(self, tmp_path):
        """Test logging verification attempt"""
        log_dir = tmp_path / "logs"
        logger = AuditLogger(log_dir=str(log_dir), enable_audit_trail=True)

        verification_result = {
            "status": "accepted",
            "confidence_score": 0.92,
            "max_similarity": 0.88
        }

        logger.log_verification_attempt(
            customer_id="TEST123",
            verification_result=verification_result
        )

        # Check log file was created
        log_files = list(log_dir.glob("audit_*.jsonl"))
        assert len(log_files) > 0


class TestAPIIntegration:
    """Integration tests for API"""

    @pytest.fixture
    def client(self):
        """Create test client"""
        from fastapi.testclient import TestClient
        from main import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        """Test health check endpoint"""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data

    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "SigNet - Signature Verification API"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

