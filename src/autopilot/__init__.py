"""ticket-autopilot: route a support ticket, hand it to a person, or flag it as something new."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str) -> dict:
    """Read config/<name>.yaml."""
    return yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text())
