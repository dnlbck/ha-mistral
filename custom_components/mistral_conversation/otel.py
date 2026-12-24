"""Keep the Mistral SDK importable when the installed OpenTelemetry is damaged.

The SDK imports OpenTelemetry unconditionally and Home Assistant keeps one
site-packages tree for every integration. A package install that is cut short
can leave a package with its metadata intact but modules missing, and Python
resolves a directory without ``__init__.py`` as an empty namespace package.
Home Assistant checks requirements by version, so nothing repairs it and this
integration could not be imported at all (seen after another integration's
update rewrote ``opentelemetry-api``).

The integration bundles a copy of that package for this case. It is only
read for the modules an import fails on, and nothing on disk is changed.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from collections.abc import Callable
from pathlib import Path

from .const import LOGGER

PACKAGE = "opentelemetry"
VENDOR_DIR = Path(__file__).parent / "_vendor"

# A damaged module can need another damaged one, which takes two passes: one
# to find out and one to load it. The bundled copy has about 45 modules.
MAX_REPAIRS = 100

# The module an import error names, as in "No module named 'opentelemetry.x'"
# and "cannot import name 'inject' from 'opentelemetry.propagate'"
_FAILED_MODULE = re.compile(r"'(opentelemetry(?:\.\w+)*)'")
# A missing subpackage imported from the top-level package is reported as
# "cannot import name 'context' from 'opentelemetry'", naming the attribute
# instead of the module.
_MISSING_SUBPACKAGE = re.compile(
    r"cannot import name '([A-Za-z_]\w*)' from 'opentelemetry'"
)


def ensure_sdk_importable() -> None:
    """Import what the integration imports from the Mistral SDK.

    Lets a damaged OpenTelemetry surface here, where it can be repaired,
    instead of in the imports that follow.
    """

    def probe() -> None:
        for module in (
            "mistralai.client",
            "mistralai.client.models",
            "mistralai.client.errors",
        ):
            importlib.import_module(module)

    ensure_importable(probe)


def ensure_importable(probe: Callable[[], object]) -> None:
    """Run ``probe``, repairing OpenTelemetry first when it fails because of it.

    ``probe`` imports something that needs OpenTelemetry. Errors that name
    another module are raised unchanged.
    """
    try:
        probe()
    except ImportError as err:
        failed = _failed_module(err)
        if failed is None:
            raise
        original = err
    else:
        return

    # Imports that have not happened yet find missing modules in the copy too.
    # It goes last, so a module of the installed package keeps precedence.
    if str(VENDOR_DIR) not in sys.path:
        sys.path.append(str(VENDOR_DIR))
    importlib.invalidate_caches()

    repaired = False
    for _ in range(MAX_REPAIRS):
        try:
            # False once the copy has no such module
            if not _load_bundled(failed):
                break
            probe()
        except ImportError as err:
            # The module just loaded may need another damaged one
            failed = _failed_module(err)
            if failed is None:
                raise
        else:
            repaired = True
            break
    if not repaired:
        # Still broken: raise the import error the integration would have raised
        probe()

    LOGGER.warning(
        "The OpenTelemetry package installed in Home Assistant is unusable "
        "(%s). Mistral runs on the bundled copy of opentelemetry-api for this "
        "session. Reinstalling opentelemetry-api fixes integrations that "
        "share it",
        original,
    )


def _failed_module(err: ImportError) -> str | None:
    """Return the OpenTelemetry module an import error stems from, if any."""
    for name in (err.name, *_FAILED_MODULE.findall(str(err))):
        if not name or name.split(".")[0] != PACKAGE:
            continue
        if name == PACKAGE and (missing := _MISSING_SUBPACKAGE.search(str(err))):
            return f"{PACKAGE}.{missing.group(1)}"
        return name
    return None


def _load_bundled(name: str) -> bool:
    """Load a module from the bundled copy under its real name.

    Takes the place of what is cached for ``name``, such as the empty
    namespace package a directory without ``__init__.py`` resolves to.
    Returns False when the copy has no such module.
    """
    path = _bundled_path(name)
    if path is None:
        return False
    spec = importlib.util.spec_from_file_location(
        name,
        path,
        submodule_search_locations=[str(path.parent)]
        if path.name == "__init__.py"
        else None,
    )
    module = importlib.util.module_from_spec(spec)
    replaced = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        # Leave the same state behind the import system does
        if replaced is None:
            del sys.modules[name]
        else:
            sys.modules[name] = replaced
        raise
    # The import system binds a submodule on its package, for
    # "from opentelemetry import x". The package can still be missing when
    # this module was loaded ahead of it because its import is what failed.
    parent, _, child = name.rpartition(".")
    package = (
        sys.modules[parent]
        if parent in sys.modules
        else importlib.import_module(parent)
    )
    setattr(package, child, module)
    return True


def _bundled_path(name: str) -> Path | None:
    """Return the file of a module in the bundled copy, or None."""
    base = VENDOR_DIR.joinpath(*name.split("."))
    for path in (base / "__init__.py", base.with_name(f"{base.name}.py")):
        if path.is_file():
            return path
    return None
