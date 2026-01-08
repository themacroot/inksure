"""
Audit logging for signature verification attempts
Provides compliance and security tracking
"""
import json
import structlog
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path


class AuditLogger:
    """
    Comprehensive audit logging for signature verification
    """
    def __init__(self, log_dir: str = "logs", enable_audit_trail: bool = True):
        """
        Args:
            log_dir: Directory to store audit logs
            enable_audit_trail: Enable/disable audit logging
        """
        self.log_dir = Path(log_dir)
        self.enable_audit_trail = enable_audit_trail

        # Create log directory
        if self.enable_audit_trail:
            self.log_dir.mkdir(exist_ok=True)

        # Configure structured logging
        structlog.configure(
            processors=[
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer()
            ]
        )

        self.logger = structlog.get_logger()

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
            request_metadata: Additional request metadata (IP, device, etc.)
        """
        if not self.enable_audit_trail:
            return

        log_entry = {
            "event": "signature_verification",
            "timestamp": datetime.now().isoformat(),
            "customer_id": customer_id,
            "status": verification_result.get("status"),
            "confidence_score": verification_result.get("confidence_score"),
            "max_similarity": verification_result.get("max_similarity"),
            "requires_manual_review": verification_result.get("requires_manual_review"),
            "metadata": request_metadata or {}
        }

        # Write to log
        self.logger.info(log_entry["event"], **{k: v for k, v in log_entry.items() if k != "event"})

        # Also write to daily log file
        self._write_to_file(log_entry)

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
        if not self.enable_audit_trail:
            return

        log_entry = {
            "event": "manual_review",
            "timestamp": datetime.now().isoformat(),
            "customer_id": customer_id,
            "reviewer_id": reviewer_id,
            "decision": decision,
            "notes": notes
        }

        self.logger.info(log_entry["event"], **{k: v for k, v in log_entry.items() if k != "event"})
        self._write_to_file(log_entry)

    def log_error(
        self,
        customer_id: str,
        error_type: str,
        error_message: str,
        stack_trace: Optional[str] = None
    ):
        """
        Log errors during verification

        Args:
            customer_id: Customer identifier
            error_type: Type of error
            error_message: Error message
            stack_trace: Optional stack trace
        """
        log_entry = {
            "event": "verification_error",
            "timestamp": datetime.now().isoformat(),
            "customer_id": customer_id,
            "error_type": error_type,
            "error_message": error_message,
            "stack_trace": stack_trace
        }

        self.logger.error(log_entry["event"], **{k: v for k, v in log_entry.items() if k != "event"})
        self._write_to_file(log_entry)

    def log_security_event(
        self,
        event_type: str,
        customer_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        """
        Log security-related events

        Args:
            event_type: Type of security event
            customer_id: Optional customer identifier
            details: Additional event details
        """
        log_entry = {
            "event": "security_event",
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "customer_id": customer_id,
            "details": details or {}
        }

        self.logger.warning(log_entry["event"], **{k: v for k, v in log_entry.items() if k != "event"})
        self._write_to_file(log_entry)

    def _write_to_file(self, log_entry: Dict[str, Any]):
        """
        Write log entry to daily log file

        Args:
            log_entry: Log entry dictionary
        """
        if not self.enable_audit_trail:
            return

        # Create daily log file
        date_str = datetime.now().strftime("%Y-%m-%d")
        log_file = self.log_dir / f"audit_{date_str}.jsonl"

        try:
            with open(log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
        except Exception as e:
            print(f"Error writing to audit log: {e}")

    def get_customer_history(
        self,
        customer_id: str,
        limit: int = 100
    ) -> list:
        """
        Retrieve verification history for a customer

        Args:
            customer_id: Customer identifier
            limit: Maximum number of records to return

        Returns:
            List of verification attempts
        """
        history = []

        # Read recent log files
        log_files = sorted(self.log_dir.glob("audit_*.jsonl"), reverse=True)

        for log_file in log_files[:7]:  # Last 7 days
            try:
                with open(log_file, 'r') as f:
                    for line in f:
                        entry = json.loads(line)
                        if entry.get('customer_id') == customer_id:
                            history.append(entry)

                            if len(history) >= limit:
                                return history
            except Exception as e:
                print(f"Error reading log file {log_file}: {e}")

        return history

