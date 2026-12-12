"""Print the --ignore-vuln flags of the CI audit from .github/audit-ignores.toml.

An entry counts only while it is not expired, its review window is at most MAX_DAYS, and its
package is still pinned to the reviewed version in requirements.txt. Every other entry is dropped
(with a warning on stderr), so the audit reports that advisory again.

    python scripts/audit_ignores.py   # e.g. --ignore-vuln PYSEC-2025-217 --ignore-vuln ...
"""

from __future__ import annotations

import datetime as dt
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IGNORES = ROOT / ".github" / "audit-ignores.toml"
LOCK = ROOT / "requirements.txt"
MAX_DAYS = 90


def pins(lock: str) -> dict[str, str]:
    return {m[1].lower(): m[2] for m in re.finditer(r"^([A-Za-z0-9_.-]+)==(\S+)", lock, re.M)}


def active(entries: list[dict], pinned: dict[str, str], today: dt.date) -> tuple[list[str], list[str]]:
    """(IDs still ignored, reasons for the dropped entries)."""
    keep, dropped = [], []
    for e in entries:
        if e["expires"] < today:
            dropped.append(f"{e['id']}: expired on {e['expires']}, re-review or upgrade {e['package']}")
        elif (e["expires"] - e["reviewed"]).days > MAX_DAYS:
            dropped.append(f"{e['id']}: expiry more than {MAX_DAYS} days after the review")
        elif pinned.get(e["package"].lower()) != e["version"]:
            dropped.append(f"{e['id']}: reviewed for {e['package']} {e['version']}, which is no longer the pin")
        else:
            keep.append(e["id"])
    return keep, dropped


def main() -> None:
    entries = tomllib.loads(IGNORES.read_text(encoding="utf-8")).get("ignore", [])
    keep, dropped = active(entries, pins(LOCK.read_text(encoding="utf-8")), dt.datetime.now(dt.UTC).date())
    for reason in dropped:
        print(f"audit-ignores: dropped {reason}", file=sys.stderr)
    print(" ".join(f"--ignore-vuln {i}" for i in keep))


if __name__ == "__main__":
    main()
