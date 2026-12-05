"""Fail-closed validation of the resolved ``prometheus_client`` package.

LP-0MXAB72LA0041NM3
-------------------
On 2026-12-04 the proxy was restarted from the repository root. ``python -m``
prepends the *working directory* to ``sys.path``, so ``import prometheus_client``
resolved to the tracked pytest stub at ``<checkout>/prometheus_client.py``
instead of the installed distribution in ``site-packages``. The stub makes
``proxy.metrics._enabled`` true while ``generate_latest()`` returns a fixed
four-line payload, so ``/metrics`` kept answering HTTP 200 — ``up`` stayed 1 —
while every real series (``llama_slots_busy``, the slot heartbeat,
``proxy_http_errors_total``, ...) silently disappeared. No alert fired for ~19 h
and the usage report could not measure GPU work for that window.

This module makes that failure impossible to ship silently:

* :func:`inspect_prometheus_client` classifies what was actually imported —
  the installed package (``real``), nothing (``absent``), or a shadowing module
  such as the repo-root stub (``shadowed``).
* :func:`assert_real_prometheus_client` raises on a shadowing module, which the
  server lifespan turns into a clear startup failure instead of a fake scrape.
* running this file directly (``python proxy/proxy/prometheus_guard.py``) is the
  launcher preflight used by ``proxy/scripts/start-proxy.sh``. It is invoked as a
  script, not via ``-m``, so it never imports the heavy ``proxy`` package (which
  pulls in ``httpx`` and the rest of the server stack) just to validate a stdlib
  import. Exit codes: ``0`` real/absent, ``2`` shadowed, ``3`` absent with
  ``--require-real``.

``absent`` is deliberately *not* an error by default: a deployment without the
optional client already degrades honestly (``/metrics`` says metrics are
disabled). Only a module that pretends to be ``prometheus_client`` while not
being the installed distribution is fatal — that is the case that serves fake
data.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import sys
from pathlib import Path
from types import ModuleType

#: The class of a validated import.
STATUS_REAL = "real"
STATUS_ABSENT = "absent"
STATUS_SHADOWED = "shadowed"

#: Import name and the PyPI distribution that must own it.
PACKAGE_NAME = "prometheus_client"
DISTRIBUTION_NAME = "prometheus-client"

#: The tracked pytest stub lives at the checkout root (``<checkout>/prometheus_client.py``).
#: This module lives at ``<checkout>/proxy/proxy/prometheus_guard.py``, so its
#: grandparent is the checkout root — launch-directory independent.
_CHECKOUT_ROOT = Path(__file__).resolve().parents[2]
_STUB_PATH = _CHECKOUT_ROOT / f"{PACKAGE_NAME}.py"


def stub_path() -> Path:
    """Return the path of the tracked repo-root pytest stub."""
    return _STUB_PATH


def _installed_module_files() -> set[str] | None:
    """Return the resolved on-disk paths owned by the installed distribution.

    ``None`` means the distribution is not installed (or publishes no file
    list), which the caller handles as "not verifiable".
    """
    try:
        dist = importlib.metadata.distribution(DISTRIBUTION_NAME)
    except importlib.metadata.PackageNotFoundError:
        return None
    files = dist.files
    if not files:
        return None
    owned: set[str] = set()
    for entry in files:
        name = str(entry)
        if not name.endswith(".py"):
            continue
        try:
            owned.add(str(dist.locate_file(entry).resolve()))
        except Exception:  # pragma: no cover - defensive (broken metadata)
            continue
    return owned


def inspect_prometheus_client(module: ModuleType | None = None) -> tuple[str, str]:
    """Classify the resolved ``prometheus_client``.

    Args:
        module: The imported module to inspect. When ``None`` the active
            ``prometheus_client`` import is used (the same one ``proxy.metrics``
            sees), so the result reflects what the process would actually serve.

    Returns:
        ``(status, detail)`` where *status* is :data:`STATUS_REAL`,
        :data:`STATUS_ABSENT` or :data:`STATUS_SHADOWED`, and *detail* is a
        human-readable explanation (the resolved path for ``real``).
    """
    if module is None:
        try:
            module = importlib.import_module(PACKAGE_NAME)
        except ImportError as exc:
            return STATUS_ABSENT, f"{PACKAGE_NAME} is not importable: {exc}"

    module_file = getattr(module, "__file__", None)
    if not module_file:
        return STATUS_SHADOWED, (
            f"{PACKAGE_NAME} resolved to a module without __file__ ({module!r}); "
            "that is not the installed distribution"
        )

    try:
        resolved = Path(module_file).resolve()
    except (OSError, RuntimeError) as exc:  # pragma: no cover - defensive
        return STATUS_SHADOWED, (
            f"could not resolve the path of {PACKAGE_NAME} ({module_file!r}): {exc}"
        )

    if resolved == _STUB_PATH:
        return STATUS_SHADOWED, (
            "the repo-root test stub shadowed the installed package: "
            f"{resolved}; the real prometheus_client must come from site-packages"
        )

    # The genuine distribution is a package: <site-packages>/prometheus_client/__init__.py.
    # A single-file shadow module (the stub, a vendored shim, ...) never matches.
    if resolved.name != "__init__.py" or resolved.parent.name != PACKAGE_NAME:
        return STATUS_SHADOWED, (
            f"{PACKAGE_NAME} resolved to a non-package module at {resolved}; the "
            "installed distribution is a package "
            f"({PACKAGE_NAME}/__init__.py)"
        )

    owned = _installed_module_files()
    if owned is None:
        return STATUS_SHADOWED, (
            f"{PACKAGE_NAME} at {resolved} is not owned by an installed "
            f"'{DISTRIBUTION_NAME}' distribution"
        )
    if str(resolved) not in owned:
        return STATUS_SHADOWED, (
            f"{PACKAGE_NAME} at {resolved} is outside the installed "
            f"'{DISTRIBUTION_NAME}' distribution"
        )

    return STATUS_REAL, str(resolved)


def assert_real_prometheus_client(
    module: ModuleType | None = None, *, allow_absent: bool = False
) -> tuple[str, str]:
    """Return ``(status, detail)`` or raise when the import must not be trusted.

    A *shadowed* import always raises :class:`RuntimeError`: it is the exact
    condition that silently served a fake ``/metrics`` payload
    (LP-0MXAB72LA0041NM3). An *absent* import raises only when
    ``allow_absent`` is false, so callers can preserve the existing honest
    "metrics disabled" degradation; the server lifespan and the launcher
    preflight both allow absence (a deployment without the optional client
    reports metrics disabled, and the monitoring alert covers the missing
    series).
    """
    status, detail = inspect_prometheus_client(module)
    if status == STATUS_REAL:
        return status, detail
    if status == STATUS_ABSENT and allow_absent:
        return status, detail
    if status == STATUS_ABSENT:
        raise RuntimeError(
            f"{PACKAGE_NAME} is not installed: {detail}. Install the proxy "
            "requirements, or launch a build that does not require metrics."
        )
    raise RuntimeError(
        f"{PACKAGE_NAME} resolved to a shadowing module, not the installed "
        f"distribution: {detail}. Refusing to start so /metrics cannot serve a "
        "fake payload (which would silently disable every proxy alert and the "
        "GPU-workload recording rule). Launch via proxy/scripts/start-proxy.sh "
        "(it normalises the working directory) and remove any "
        f"{PACKAGE_NAME}.py stub from the working directory or PYTHONPATH."
    )


def main(argv: list[str] | None = None) -> int:
    """CLI: validate the resolved client and print the outcome.

    Exit codes: 0 real (or absent without ``--require-real``), 2 shadowed, and
    3 for absent when ``--require-real`` is given. A distinct shadow code lets
    the launcher refuse only on a real shadow verdict, not on an unexpected
    crash. The success line names the resolved path, so a deploy can record
    exactly which file is serving ``/metrics``.
    """
    parser = argparse.ArgumentParser(
        prog="prometheus_guard.py",
        description="Fail closed when prometheus_client is a shadowing stub.",
    )
    parser.add_argument(
        "--require-real",
        action="store_true",
        help="treat an absent prometheus_client as a failure (strict verification)",
    )
    args = parser.parse_args(argv)

    status, detail = inspect_prometheus_client()
    if status == STATUS_REAL:
        print(f"{PACKAGE_NAME} OK: {detail}")
        return 0
    if status == STATUS_ABSENT:
        if args.require_real:
            print(
                f"ERROR: {PACKAGE_NAME} is not installed: {detail}",
                file=sys.stderr,
            )
            return 3
        print(f"{PACKAGE_NAME} not installed ({detail}); metrics will be disabled")
        return 0

    # Shadowed: never let this reach a scrape. Exit 2 is distinct so the
    # launcher can tell a real shadow verdict from an unexpected crash (exit 1)
    # that must not be misreported as a shadow.
    print(
        f"ERROR: {PACKAGE_NAME} is shadowed: {detail}",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised via CLI tests
    # Mirror `python -m` cwd resolution so the guard sees the same
    # prometheus_client the uvicorn launcher will. A plain `python file.py`
    # puts the *script's* directory on sys.path[0], not cwd, which would hide a
    # stub that the `-m uvicorn` process (cwd at sys.path[0]) would import.
    import os as _os

    if _os.getcwd() not in sys.path:
        sys.path.insert(0, _os.getcwd())
    raise SystemExit(main())
