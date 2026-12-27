#!/usr/bin/env python3
"""Apply the canonical ``local-preferred`` work-client config (LP-0MXNUFNZM003YTA9).

The tracked fragment ``config/pi-agent/local-preferred-client.json`` makes work
clients send ``X-Local-Preference: local-preferred`` and retry the proxy's
retryable ``429`` deferral responses honouring ``Retry-After``:

* **pi / herdr work sessions** — ``~/.pi/agent/models.json`` gains the header
  on the ``Local Proxy`` provider; ``~/.pi/agent/settings.json`` gains
  ``retry.provider.maxRetries`` and ``retry.provider.maxRetryDelayMs``.
* **opencode work sessions** — ``~/.config/opencode/opencode.json`` gains the
  header on the ``llama-local`` provider's ``options.headers``.

The merge is additive and idempotent: only the named keys are written, everything
else in the live files is preserved, and a timestamped ``.bak.<ts>`` backup is
written beside a file only when it actually changes. ``--check`` reports drift
without writing; ``--dry-run`` shows what would change without writing.

Usage::

    scripts/apply_local_preferred_client_config.py            # apply
    scripts/apply_local_preferred_client_config.py --check    # drift check (exit 1)
    scripts/apply_local_preferred_client_config.py --dry-run  # preview
    scripts/apply_local_preferred_client_config.py --json     # machine output
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_CANONICAL = REPO_ROOT / "config" / "pi-agent" / "local-preferred-client.json"
DEFAULT_PI_AGENT_DIR = Path.home() / ".pi" / "agent"
DEFAULT_OPENCODE_CONFIG = Path.home() / ".config" / "opencode" / "opencode.json"
PREFERENCE_HEADER = "X-Local-Preference"


def _load_json(path: Path, *, missing: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load *path*, returning *missing* (or ``{}``) when the file does not exist."""
    if not path.is_file():
        return json.loads(json.dumps(missing or {}))
    return json.loads(path.read_text(encoding="utf-8"))


def _set_header(headers: dict[str, Any], name: str, value: str) -> None:
    """Set ``headers[name] = value``, replacing any case variant of the key."""
    lowered = name.lower()
    for existing in list(headers):
        if str(existing).lower() == lowered:
            if existing != name:
                del headers[existing]
    headers[name] = value


def _merge_pi_models(data: dict[str, Any], fragment: dict[str, Any]) -> dict[str, Any]:
    for provider_name, provider_fragment in fragment.get("providers", {}).items():
        provider = data.setdefault("providers", {}).setdefault(provider_name, {})
        headers = provider.setdefault("headers", {})
        for header_name, header_value in provider_fragment.get("headers", {}).items():
            _set_header(headers, header_name, header_value)
    return data


def _deep_merge(target: dict[str, Any], fragment: dict[str, Any]) -> dict[str, Any]:
    for key, value in fragment.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value
    return target


def _merge_opencode(data: dict[str, Any], fragment: dict[str, Any]) -> dict[str, Any]:
    for provider_name, provider_fragment in fragment.get("provider", {}).items():
        provider = data.setdefault("provider", {}).setdefault(provider_name, {})
        options = provider.setdefault("options", {})
        headers = options.setdefault("headers", {})
        for header_name, header_value in (
            provider_fragment.get("options", {}).get("headers", {}).items()
        ):
            _set_header(headers, header_name, header_value)
    return data


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialised = json.dumps(data, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialised)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _backup(path: Path, stamp: str) -> Path | None:
    if not path.is_file():
        return None
    backup = path.with_name(f"{path.name}.bak.{stamp}")
    backup.write_bytes(path.read_bytes())
    return backup


def _apply_one(
    *,
    target: str,
    path: Path,
    fragment: dict[str, Any],
    merger,
    default_shape: dict[str, Any],
    check: bool,
    dry_run: bool,
    stamp: str,
) -> dict[str, Any]:
    existed = path.is_file()
    current = _load_json(path, missing=default_shape)
    merged = merger(json.loads(json.dumps(current)), fragment)
    changed = merged != current or not existed
    entry: dict[str, Any] = {
        "target": target,
        "path": str(path),
        "status": "unchanged",
        "backup": None,
    }
    if not changed:
        return entry
    if check:
        entry["status"] = "drift" if existed else "missing"
        return entry
    if dry_run:
        entry["status"] = "would-change" if existed else "would-create"
        return entry
    backup = _backup(path, stamp)
    if backup is not None:
        entry["backup"] = str(backup)
    _atomic_write(path, merged)
    entry["status"] = "changed" if existed else "created"
    return entry


def apply_config(
    *,
    pi_agent_dir: Path,
    opencode_config: Path,
    canonical_path: Path = DEFAULT_CANONICAL,
    check: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Merge the canonical client fragment into the live pi/opencode files.

    Returns a report dict with ``success``, ``mode``, ``drift`` and per-target
    ``targets``. ``check`` and ``dry_run`` never write. A successful ``check``
    has ``success=True, drift=False``; drift/missing targets set
    ``success=False, drift=True``.
    """
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    targets = [
        _apply_one(
            target="pi-models",
            path=pi_agent_dir / "models.json",
            fragment=canonical.get("pi_models", {}),
            merger=_merge_pi_models,
            default_shape={"providers": {}},
            check=check,
            dry_run=dry_run,
            stamp=stamp,
        ),
        _apply_one(
            target="pi-settings",
            path=pi_agent_dir / "settings.json",
            fragment=canonical.get("pi_settings", {}),
            merger=_deep_merge,
            default_shape={},
            check=check,
            dry_run=dry_run,
            stamp=stamp,
        ),
        _apply_one(
            target="opencode",
            path=opencode_config,
            fragment=canonical.get("opencode", {}),
            merger=_merge_opencode,
            default_shape={"provider": {}},
            check=check,
            dry_run=dry_run,
            stamp=stamp,
        ),
    ]
    if check or dry_run:
        drift = any(t["status"] != "unchanged" for t in targets)
        success = (not drift) if check else True
        mode = "check" if check else "dry-run"
        return {"success": success, "mode": mode, "drift": drift, "targets": targets}
    return {"success": True, "mode": "apply", "drift": False, "targets": targets}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply the canonical local-preferred client config"
    )
    parser.add_argument(
        "--canonical", type=Path, default=DEFAULT_CANONICAL,
        help="canonical client fragment JSON",
    )
    parser.add_argument(
        "--pi-agent-dir", type=Path, default=DEFAULT_PI_AGENT_DIR,
        help="pi agent config directory (models.json, settings.json)",
    )
    parser.add_argument(
        "--opencode-config", type=Path, default=DEFAULT_OPENCODE_CONFIG,
        help="opencode config file",
    )
    parser.add_argument("--check", action="store_true", help="report drift only")
    parser.add_argument("--dry-run", action="store_true", help="preview changes")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    report = apply_config(
        pi_agent_dir=args.pi_agent_dir,
        opencode_config=args.opencode_config,
        canonical_path=args.canonical,
        check=args.check,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"mode={report['mode']} drift={report['drift']}")
        for target in report["targets"]:
            line = f"  {target['target']}: {target['status']} ({target['path']})"
            if target.get("backup"):
                line += f" backup={target['backup']}"
            print(line)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
