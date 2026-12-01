"""Allow the CLI to return a translation, but never execute tools for subtitle data."""
import json
import sys


def main():
    try:
        event = json.load(sys.stdin)
        allowed = event.get("toolCall", {}).get("name") == "finish"
    except (ValueError, AttributeError):
        allowed = False
    print(json.dumps({"decision": "allow" if allowed else "deny",
                      "reason": "Subtitle translation may only return its structured result"}))


if __name__ == "__main__":
    main()
