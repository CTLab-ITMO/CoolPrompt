import re
from decimal import Decimal


def clip(x, left, right):
    if x < left:
        return left
    if x > right:
        return right
    return x


def mean(lst):
    return sum(lst) / len(lst)


def extract_number_from_text(text):
    """Return the last integer or decimal number found in ``text``."""

    found = re.findall(r"-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?", str(text))
    if not found:
        return ""
    value = Decimal(found[-1].replace(",", ""))
    return format(value.normalize(), "f") if value else "0"
