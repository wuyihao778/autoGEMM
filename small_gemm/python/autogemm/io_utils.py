import random
import string
from pathlib import Path


def make_uniq_id(length: int = 8) -> str:
    return "".join(random.choices(string.ascii_uppercase, k=length))


def write_text(path: str | Path, content: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")

