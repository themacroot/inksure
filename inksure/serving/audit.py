"""
Audit Logging for Signature Verification
Provides compliance and security tracking
"""
import json
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path
from loguru import logger


class AuditLogger:
    """
    Comprehensive audit logging for signature verification
    Supports file-based and structured logging
    """

    def __init__(
        self,
        log_dir: str = "logs",
        enable_audit_trail: bool = True
    ):
        """
        Initialize audit logger

        Args:
            log_dir: Directory to store audit logs
            enable_audit_trail: Enable/disable audit logging
        """
        self.log_dir = Path(log_dir)
        self.enable_audit_trail = enable_audit_trail

        if self.enable_audit_trail:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def _get_daily_log_file(self) -> Path:
        """Get path to current day's audit log file"""
        date_str = datetime.now().strftime("%Y-%m-%d")
        return self.log_dir / f"audit_{date_str}.jsonl"

    def _write_entry(self, entry: Dict[str, Any]):
        """Write entry to daily log file"""
        if not self.enable_audit_trail:
            return

        log_file = self._get_daily_log_file()
        with open(log_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')

    def log_verification_attempt(
        self,
        customer_id: str,
        verification_result: Dict[str, Any],
        request_metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log a verification attempt

        Args:
            customer_id: Customer identifier
            verification_result: Result of verification
            request_metadata: Additional request metadata
        """
        entry = {
            "event": "signature_verification",
            "timestamp": datetime.now().isoformat(),
            "customer_id": customer_id,
            "status": verification_result.get("verification_status") or verification_result.get("classification"),
            "confidence_score": verification_result.get("confidence_score") or verification_result.get("confidence"),
            "max_similarity": verification_result.get("max_similarity") or verification_result.get("genuine_probability"),
            "requires_manual_review": verification_result.get("requires_manual_review", False),
            "metadata": request_metadata or {}
        }

        # Format confidence safely (handle None)
        conf_score = entry['confidence_score']
        conf_str = f"{conf_score:.4f}" if conf_score is not None else "N/A"

        logger.info(
            f"Verification: customer={customer_id} | "
            f"status={entry['status']} | "
            f"confidence={conf_str}"
        )

        self._write_entry(entry)

    def log_manual_review(
        self,
        customer_id: str,
        reviewer_id: str,
        decision: str,
        notes: Optional[str] = None
    ):
        """
        Log manual review decision

        Args:
            customer_id: Customer identifier
            reviewer_id: Reviewer identifier
            decision: Review decision (approved/rejected)
            notes: Optional review notes
        """
        entry = {
            "event": "manual_review",
            "timestamp": datetime.now().isoformat(),
            "customer_id": customer_id,
            "reviewer_id": reviewer_id,
            "decision": decision,
            "notes": notes
        }

        logger.info(
            f"Manual review: customer={customer_id} | "
            f"reviewer={reviewer_id} | "
            f"decision={decision}"
        )

        self._write_entry(entry)

    def log_security_event(
        self,
        event_type: str,
        customer_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        """
        Log security-related event

        Args:
            event_type: Type of security event
            customer_id: Customer identifier (optional)
            details: Additional details
        """
        entry = {
            "event": "security_event",
            "event_type": event_type,
            "timestamp": datetime.now().isoformat(),
            "customer_id": customer_id,
            "details": details or {}
        }

        logger.warning(f"Security event: type={event_type} | customer={customer_id}")

        self._write_entry(entry)

    def log_error(
        self,
        customer_id: Optional[str],
        error_type: str,
        error_message: str
    ):
        """
        Log error event

        Args:
            customer_id: Customer identifier (optional)
            error_type: Type of error
            error_message: Error message
        """
        entry = {
            "event": "error",
            "timestamp": datetime.now().isoformat(),
            "customer_id": customer_id,
            "error_type": error_type,
            "error_message": error_message
        }

        logger.error(f"Error: type={error_type} | message={error_message}")

        self._write_entry(entry)

