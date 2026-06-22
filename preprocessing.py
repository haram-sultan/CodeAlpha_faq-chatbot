import string


def clean_text(text):
    """Tokenizes, cleans, removes punctuation, and converts text to lowercase."""
    # 1. Lowercase conversion
    text = text.lower()

    # 2. Punctuation removal
    text = "".join([char for char in text if char not in string.punctuation])

    # 3. Simple Custom Stopwords List
    stopwords = {
        "is",
        "the",
        "a",
        "an",
        "are",
        "to",
        "for",
        "in",
        "on",
        "of",
        "what",
        "how",
        "do",
        "i",
        "you",
        "my",
        "with",
    }

    # Tokenization (Splitting words) and filtering stopwords
    words = text.split()
    cleaned_words = [word for word in words if word not in stopwords]

    # Rejoining into clean sentence
    return " ".join(cleaned_words)