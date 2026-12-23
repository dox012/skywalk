"""Key names used by the command grammar and their aliases (Windows)."""

from __future__ import annotations

KEY_NAMES = frozenset(
    {
        *"abcdefghijklmnopqrstuvwxyz",
        *"0123456789",
        "=",
        "+",
        "-",
        "]",
        "[",
        "'",
        ";",
        "\\",
        ",",
        "/",
        ".",
        "`",
        "return",
        "tab",
        "space",
        "delete",
        "escape",
        "forwarddelete",
        "home",
        "end",
        "pageup",
        "pagedown",
        "left",
        "right",
        "down",
        "up",
        "help",
        "capslock",
        *[f"f{n}" for n in range(1, 13)],
        "volumeup",
        "volumedown",
        "mute",
        "cmd",
        "shift",
        "option",
        "control",
        "fn",
        "rightcmd",
        "rightshift",
        "rightoption",
        "rightcontrol",
    }
)

ALIASES: dict[str, str] = {
    "command": "cmd",
    "meta": "cmd",
    "super": "cmd",
    "win": "cmd",
    "rightwin": "rightcmd",
    "rightalt": "rightoption",
    "rightctrl": "rightcontrol",
    "alt": "option",
    "opt": "option",
    "ctrl": "control",
    "ctl": "control",
    "enter": "return",
    "ret": "return",
    "esc": "escape",
    "backspace": "delete",
    "bksp": "delete",
    "del": "forwarddelete",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "page_up": "pageup",
    "page_down": "pagedown",
    "arrowleft": "left",
    "arrowright": "right",
    "arrowup": "up",
    "arrowdown": "down",
    "spacebar": "space",
    "minus": "-",
    "equal": "=",
    "equals": "=",
    "comma": ",",
    "period": ".",
    "slash": "/",
    "backslash": "\\",
    "semicolon": ";",
    "quote": "'",
    "backtick": "`",
    "grave": "`",
    "plus": "+",
}

MODIFIERS = frozenset({"shift", "control", "option", "cmd", "fn", "rightshift", "rightcontrol", "rightoption", "rightcmd"})


def normalize_key(name: str) -> str | None:
    """Return the canonical key name, or None if unknown."""
    k = name.strip().lower()
    if not k:
        return None
    if len(k) == 1 and k in KEY_NAMES:
        return k
    # The literal Delete key is forward delete; Backspace stays delete.
    if k == "delete":
        return "forwarddelete"
    k = ALIASES.get(k, k)
    return k if k in KEY_NAMES else None


def parse_combo(combo: str) -> list[str] | None:
    """ "ctrl+shift+t" -> ["control", "shift", "t"]; None if any key is unknown."""
    text = combo.strip()
    if text == "+":
        return None
    parts = [p for p in text.replace(" ", "").split("+")]
    # "ctrl++" means control and "+"; treat empty trailing part as "+"
    if parts and parts[-1] == "" and text.endswith("++"):
        parts = parts[:-2] + ["+"]
    keys: list[str] = []
    for p in parts:
        if not p:
            return None
        n = normalize_key(p)
        if n is None:
            return None
        keys.append(n)
    return keys or None
