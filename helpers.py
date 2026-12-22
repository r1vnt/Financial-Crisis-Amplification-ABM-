import re

def clean_filename(value: str) -> str:
    """
    Convert text into a safe file name.
    """
    value = value.strip()
    value = re.sub(r"[^A-Za-z0-9_]+", "_", value)
    return value.strip("_")