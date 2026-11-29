"""Text cleaning shared by training and prediction."""
import re
import unicodedata

# Broken-encoding sequences. Longer ones must come before the shorter "â€".
REPLACEMENTS = [
    ("â€™", "'"), ("â€˜", "'"), ("â€œ", '"'), ("â€“", "-"),
    ("â€”", "-"), ("â€¢", ""), ("â€", '"'), ("Â", ""),
]


def clean_poem(text):
    if not isinstance(text, str):
        return ""
    # Repair broken characters first: NFKC would alter some of these sequences
    for bad, good in REPLACEMENTS:
        text = text.replace(bad, good)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r", "")
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()
