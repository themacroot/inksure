"""
Test client for signature verification API
Demonstrates how to use the API from a mobile application
"""
import requests
import base64
import json
from pathlib import Path
from typing import List, Optional
import time


class SignatureVerificationClient:
    """
    Client for interacting with the Signature Verification API
    """
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Args:
            base_url: Base URL of the API
        """
        self.base_url = base_url
        self.api_url = f"{base_url}/api/v1"

    def encode_image(self, image_path: str) -> str:
        """
        Encode image file to base64

        Args:
            image_path: Path to image file

        Returns:
            Base64 encoded string
        """
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def health_check(self) -> dict:
        """
        Check API health status

        Returns:
            Health status response
        """
        response = requests.get(f"{self.api_url}/health")
        return response.json()

    def verify_signature(
        self,
        customer_id: str,
        new_signature_path: str,
        reference_signature_paths: List[str],
        reference_timestamps: Optional[List[str]] = None,
        metadata: Optional[dict] = None
    ) -> dict:
        """
        Verify a signature against reference signatures

        Args:
            customer_id: Customer identifier
            new_signature_path: Path to new signature image
            reference_signature_paths: List of paths to reference signature images
            reference_timestamps: Optional list of ISO timestamps for each reference
            metadata: Optional metadata (device info, etc.)

        Returns:
            Verification result
        """
        # Encode images
        new_signature = self.encode_image(new_signature_path)

        reference_signatures = []
        for idx, ref_path in enumerate(reference_signature_paths):
            ref_sig = {
                "image_base64": self.encode_image(ref_path),
                "timestamp": reference_timestamps[idx] if reference_timestamps else None
            }
            reference_signatures.append(ref_sig)

        # Prepare request
        request_data = {
            "customer_id": customer_id,
            "new_signature_image": new_signature,
            "reference_signatures": reference_signatures,
            "metadata": metadata
        }

        # Send request
        start_time = time.time()
        response = requests.post(
            f"{self.api_url}/verify-signature",
            json=request_data,
            headers={"Content-Type": "application/json"}
        )
        elapsed_time = time.time() - start_time

        if response.status_code == 200:
            result = response.json()
            result['client_request_time_s'] = elapsed_time
            return result
        else:
            return {
                "error": f"API returned status {response.status_code}",
                "detail": response.text
            }

    def get_customer_history(self, customer_id: str, limit: int = 10) -> dict:
        """
        Get verification history for a customer

        Args:
            customer_id: Customer identifier
            limit: Maximum number of records

        Returns:
            History records
        """
        response = requests.get(
            f"{self.api_url}/customer/{customer_id}/history",
            params={"limit": limit}
        )
        return response.json()

    def get_metrics(self) -> dict:
        """
        Get system metrics

        Returns:
            Metrics data
        """
        response = requests.get(f"{self.api_url}/metrics")
        return response.json()


def demo_usage():
    """
    Demonstrate usage of the API client
    """
    print("="*80)
    print("SigNet API Client - Demo")
    print("="*80)

    # Initialize client
    client = SignatureVerificationClient(base_url="http://localhost:8000")

    # 1. Health check
    print("\n1. Checking API health...")
    try:
        health = client.health_check()
        print(f"   Status: {health['status']}")
        print(f"   Model loaded: {health['model_loaded']}")
    except Exception as e:
        print(f"   Error: {e}")
        print("   Make sure the API is running: python main.py")
        return

    # 2. Get metrics
    print("\n2. Getting system metrics...")
    try:
        metrics = client.get_metrics()
        print(f"   Model type: {metrics['model']['type']}")
        print(f"   Acceptance threshold: {metrics['thresholds']['acceptance']}")
    except Exception as e:
        print(f"   Error: {e}")

    print("\n3. Verification Example:")
    print("""
    To test signature verification, you need:
    - A new signature image (from mobile app)
    - One or more reference signature images (stored in core banking)
    
    Example code:
    
    result = client.verify_signature(
        customer_id="CUST12345",
        new_signature_path="test_data/new_signature.png",
        reference_signature_paths=[
            "test_data/reference_sig1.png",
            "test_data/reference_sig2.png",
            "test_data/reference_sig3.png"
        ],
        reference_timestamps=[
            "2025-01-01T10:00:00",
            "2024-12-01T10:00:00",
            "2024-11-01T10:00:00"
        ],
        metadata={
            "device_type": "mobile",
            "app_version": "2.1.0",
            "ip_address": "192.168.1.100"
        }
    )
    
    Expected response:
    {
        "verification_status": "accepted",  # or "rejected" or "manual_review"
        "confidence_score": 0.92,
        "max_similarity": 0.88,
        "avg_similarity": 0.85,
        "recommendation": "Signature verified successfully...",
        "requires_manual_review": false,
        "all_similarities": [0.88, 0.85, 0.82],
        "processing_time_ms": 245.5
    }
    """)

    print("\n" + "="*80)
    print("Integration Guide for Mobile App:")
    print("="*80)
    print("""
    1. Capture signature on mobile device (canvas/stylus)
    2. Convert signature to PNG/JPEG image
    3. Encode image to base64
    4. Send POST request to /api/v1/verify-signature
    5. Handle response:
       - "accepted": Update signature in core banking
       - "rejected": Show error to customer
       - "manual_review": Queue for manual verification
    
    Security recommendations:
    - Use HTTPS in production
    - Implement API authentication (JWT/OAuth)
    - Validate image size/format before sending
    - Implement rate limiting
    - Log all verification attempts
    """)


def create_sample_request():
    """
    Create a sample request payload for documentation
    """
    sample_request = {
        "customer_id": "CUST12345",
        "new_signature_image": "iVBORw0KGgoAAAANSUhEUgAA...(base64 encoded)",
        "reference_signatures": [
            {
                "image_base64": "iVBORw0KGgoAAAANSUhEUgA...(base64 encoded)",
                "timestamp": "2025-01-01T10:00:00"
            },
            {
                "image_base64": "iVBORw0KGgoAAAANSUhEUgA...(base64 encoded)",
                "timestamp": "2024-12-01T10:00:00"
            }
        ],
        "metadata": {
            "device_type": "mobile",
            "app_version": "2.1.0",
            "ip_address": "192.168.1.100"
        }
    }

    print("\nSample API Request:")
    print(json.dumps(sample_request, indent=2))


if __name__ == "__main__":
    demo_usage()
    create_sample_request()

