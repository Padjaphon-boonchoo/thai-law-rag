"""Thai text helpers shared by parsing and retrieval."""

import re

THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"
_TO_ARABIC = str.maketrans(THAI_DIGITS, "0123456789")


def to_arabic(text: str) -> str:
    """Replace Thai digits with Arabic ones, so "มาตรา ๒๔" and "มาตรา 24" match."""
    return text.translate(_TO_ARABIC)


def normalize(text: str) -> str:
    text = to_arabic(text)
    text = text.replace("​", "")  # zero-width spaces are common in Thai web text
    text = re.sub(r"[ \t ]+", " ", text)
    return text.strip()
