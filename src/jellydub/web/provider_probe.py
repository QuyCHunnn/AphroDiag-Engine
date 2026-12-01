"""Isolated connection test using the same translator adapter as video jobs."""
import json
import sys

from ..translate import get_translator
from ..models import JellyDubError


def main():
    try:
        options = json.load(sys.stdin)
        translator = get_translator(options["translator"], model=options.get("translator_model"),
                                    base_url=options.get("translator_base_url"), device=options.get("translate_device") or "cpu")
        try:
            lines = translator.translate_batch(["Manchester United conceded 34 goals."])
        finally:
            translator.close()
        if not isinstance(lines, list) or len(lines) != 1 or not isinstance(lines[0], str) or not lines[0].strip():
            raise JellyDubError("Provider returned an invalid translation")
        print(json.dumps({"ok": True, "translation": lines[0]}, ensure_ascii=False))
    except JellyDubError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
