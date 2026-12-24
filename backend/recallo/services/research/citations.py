"""Checking that every citation the AI wrote points at a paper and page it was actually given."""
import re

GROUP = re.compile(r"\[\s*(P\d+[^\[\]]*)\]")
ONE = re.compile(r"P(\d+)(?:\s*,?\s*(?:p{1,2}\.?|page)\s*(\d+))?", re.IGNORECASE)


def tidy(text: str, pages: dict) -> str:
    """`pages` maps a source number to the set of pages read. Invalid citations are removed."""
    def fix(match):
        kept = []
        for number, page in ONE.findall(match.group(1)):
            number = int(number)
            if number not in pages:
                continue
            page = int(page) if page and int(page) in pages[number] else None
            mark = f"[P{number} p.{page}]" if page else f"[P{number}]"
            if mark not in kept:
                kept.append(mark)
        return " ".join(kept)

    return re.sub(r"[ \t]+([.,;:])", r"\1", GROUP.sub(fix, str(text))).strip()


def cited(text: str) -> set:
    return {int(number) for number, _ in ONE.findall(" ".join(GROUP.findall(str(text))))}
