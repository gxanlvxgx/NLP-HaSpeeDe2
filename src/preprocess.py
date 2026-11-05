"""
Social Media Text Normalization Module for Italian Social Texts (Twitter).
Preprocesses URLs, user mentions, hashtags, repeated characters, and punctuation.
"""

import re


def preprocess_tweet(text: str) -> str:
    """
    Applies standard social media normalization tailored for Italian tweets:
    1. Replaces URLs with [URL].
    2. Replaces user mentions with [USER].
    3. Normalizes hashtags by removing '#' but keeping the underlying word.
    4. Compresses elongated character repetitions (e.g., 'schifoooo' -> 'schifoo').
    5. Normalizes excessive punctuation (e.g., '!!!!' -> '!!').
    6. Strips multiple consecutive whitespaces.
    """
    if not isinstance(text, str):
        return ""

    # 1. Replace HTTP/HTTPS/WWW URLs
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)

    # 2. Replace User Mentions (@username)
    text = re.sub(r"@\w+", "[USER]", text)

    # 3. Clean hashtags: keep the word, drop the '#' symbol
    text = re.sub(r"#(\w+)", r"\1", text)

    # 4. Collapse character repetitions beyond 2 occurrences (e.g., 'nooooo' -> 'noo')
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # 5. Collapse excessive punctuation repetitions beyond 2 occurrences (e.g., '???!!!' -> '??!!')
    text = re.sub(r"([!?.]){3,}", r"\1\1", text)

    # 6. Normalize whitespaces
    text = re.sub(r"\s+", " ", text).strip()

    return text