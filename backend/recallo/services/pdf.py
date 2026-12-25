"""Splitting text into pieces of a set size. Reading files is in convert.py."""


def split_text(text: str, size: int, overlap: int = 0) -> list:
    """Split into pieces of at most `size` characters, breaking at natural boundaries."""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for mark in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(mark, start + size // 2, end)
                if cut != -1:
                    end = cut + len(mark)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces
