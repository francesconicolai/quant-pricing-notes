"""Model-free bounds and exact rational hedge certificates for autocalls."""

from .certificate import CertificateCheckResult, verify_certificate

__all__ = ["CertificateCheckResult", "verify_certificate"]
