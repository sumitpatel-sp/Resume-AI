# utils/preprocessing.py

def clean_text(text: str) -> str:
    return text.strip()


def chunk_text(text: str, chunk_size: int = 400):
    words = text.split()
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]


def truncate_text(text: str, max_words: int = 1500) -> str:
    words = text.split()
    return " ".join(words[:max_words])