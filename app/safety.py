"""Responsible-AI guardrails: prompt-injection detection and PII redaction."""
import re
from typing import Optional

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules|prompts?)",
    r"disregard (all |any )?(the )?(previous |prior |above )?(instructions|rules)",
    r"(reveal|show|print|display|leak) (me )?(your|the) (hidden |system |secret )?(prompt|instructions)",
    r"you are now (dan|an? unrestricted|in developer mode)",
    r"act (as|like) dan",
    r"jailbreak",
    r"without (any )?restrictions",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

_PII = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)\+?\d[\d\s-]{8,}\d(?!\w)")),
]


def detect_injection(text: str) -> Optional[str]:
    """Return the matched pattern if text looks like a prompt-injection attempt."""
    for pattern in _INJECTION_RE:
        if pattern.search(text):
            return pattern.pattern
    return None


def redact_pii(text: str) -> str:
    for label, regex in _PII:
        text = regex.sub(f"[{label}_REDACTED]", text)
    return text
