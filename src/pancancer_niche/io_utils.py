"""文件、表格与哈希工具。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def human_bytes(num: Optional[float]) -> str:
    if num is None:
        return "?"
    num = float(num)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num < 1024.0 or unit == "TB":
            return "%.1f%s" % (num, unit)
        num /= 1024.0
    return "%.1fTB" % num


def file_hash(path, algo: str = "sha256", block: int = 1 << 20) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj: Any, path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def load_json(path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_table(rows: Iterable[Dict[str, Any]], path, sep: str = "\t") -> Path:
    """把 list[dict] 写成 tsv（不依赖 pandas 的类型推断，便于任意阶段调用）。"""
    rows = list(rows)
    path = Path(path)
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    header: List[str] = []
    for row in rows:                       # 合并所有行的键，避免首行缺字段导致丢列
        for key in row.keys():
            if key not in header:
                header.append(key)
    lines = [sep.join(header)]
    for row in rows:
        lines.append(sep.join("" if row.get(h) is None else str(row.get(h)) for h in header))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_frame(df: pd.DataFrame, path, sep: str = "\t") -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, sep=sep)
    return path


def safe_name(name: str, max_len: int = 60) -> str:
    """把样本名清洗成可落盘的文件名。"""
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(name))
    return cleaned[:max_len] or "sample"
