"""A small voice menu backed by the installed VieNeu preset metadata."""
import importlib.util
import json
from pathlib import Path


def voice_catalog() -> list[dict]:
    spec = importlib.util.find_spec("vieneu")
    if not spec or not spec.origin:
        return []
    try:
        presets = json.loads((Path(spec.origin).parent / "assets/voices_v3_turbo.json").read_text(encoding="utf-8"))["presets"]
    except (OSError, ValueError, KeyError):
        return []
    names = ("Hải Đăng", "Xuân Vĩnh", "Thái Sơn", "Mai Anh", "Ngọc Huyền", "Thùy Dung", "Ngọc Trân")
    return [{"id": name, "name": name, "gender": presets[name]["gender"],
             "description": presets[name].get("description", "")}
            for name in names if name in presets and presets[name].get("gender") in {"male", "female"}]
