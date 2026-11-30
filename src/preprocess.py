
"""
Social Media Text Normalization Module for Italian Social Texts.

Applies deterministic social media normalization for the
HaSpeeDe-2 preprocessing ablation study.
"""

import re


def preprocess_tweet(text: str) -> str:
    """
    Applies social media normalization:

    1. Replaces URLs with [URL].
    2. Replaces user mentions with [USER].
    3. Removes hashtag symbols while retaining their content.
    4. Compresses repeated letters to a maximum of two.
    5. Compresses identical repeated punctuation marks.
    6. Normalizes whitespace.

    Preserves case, accents, numbers, emojis and lexical content.
    """

    if not isinstance(text, str):
        return ""

    # 1. Normalize HTTP, HTTPS and WWW URLs.
    def replace_url(match):
        url = match.group(0)
        trailing = url[len(url.rstrip(".,!?;:")):]
        return "[URL]" + trailing

    text = re.sub(
        r"(?:https?://|www\.)\S+",
        replace_url,
        text,
        flags=re.IGNORECASE
    )

    # Normalize existing URL placeholders in HaSpeeDe-2.
    text = re.sub(
        r"(?<![\w\[])URL(?![\w\]])",
        "[URL]",
        text
    )

    # 2. Normalize user mentions.
    text = re.sub(r"@\w+", "[USER]", text)

    # 3. Remove hashtag symbols, preserving lexical content.
    text = re.sub(r"#(\w+)", r"\1", text)

    # 4. Compress elongated letter repetitions.
    text = re.sub(
        r"([^\W\d_])\1{2,}",
        r"\1\1",
        text
    )

    # 5. Compress identical repeated punctuation marks.
    text = re.sub(
        r"([!?.])\1{2,}",
        r"\1\1",
        text
    )

    # 6. Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text
