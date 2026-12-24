"""Tests for the OpenTelemetry copy bundled with the integration."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import logging
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest

from custom_components.mistral_conversation import otel
from custom_components.mistral_conversation.const import LOGGER

DAMAGED = "opentelemetry.propagate"


class DamagedPackage(importlib.abc.MetaPathFinder):
    """Answer like Python does for an installed package with files missing.

    Home Assistant's site-packages is intact in the test environment, so the
    damage is put in front of the import system instead: a directory that lost
    its ``__init__.py`` is an empty namespace package and a missing file is not
    found.
    """

    def __init__(self, *names: str) -> None:
        """Remember the modules to report as damaged."""
        self.names = names

    def find_spec(self, fullname, path=None, target=None):
        """Return the spec of a damaged module, or None for any other."""
        if fullname not in self.names:
            return None
        directory = Path(path[0]) / fullname.rpartition(".")[2]
        if not directory.is_dir():
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
        spec.submodule_search_locations = [str(directory)]
        return spec


def damage(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Damage modules of the installed package and forget their intact copies."""
    monkeypatch.setattr(sys, "meta_path", [DamagedPackage(*names), *sys.meta_path])
    for name in names:
        # The bundled copy gets bound to the package in its place
        parent, _, child = name.rpartition(".")
        monkeypatch.setattr(
            sys.modules[parent], child, sys.modules[name], raising=False
        )
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))


class MissingSubpackage(importlib.abc.MetaPathFinder):
    """Answer like Python does when a top-level subpackage directory is gone."""

    def __init__(self, *names: str) -> None:
        """Remember the subpackages to report as missing."""
        self.names = names

    def find_spec(self, fullname, path=None, target=None):
        """Pretend an installed subpackage is not there."""
        if fullname in self.names:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)


def import_inject() -> None:
    """Import what the Mistral SDK needs from OpenTelemetry."""
    from opentelemetry.propagate import inject

    assert callable(inject)


def test_importable_opentelemetry_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nothing of the bundled copy comes into play when the import works."""
    unused = tmp_path / "not-on-the-path"
    monkeypatch.setattr(otel, "VENDOR_DIR", unused)
    monkeypatch.setattr(sys, "path", list(sys.path))

    otel.ensure_importable(import_inject)

    import_inject()
    # Had the guard looked for the copy, the import would have failed
    assert str(unused) not in sys.path


def test_damaged_module_is_taken_from_the_bundled_copy(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The integration keeps working and says what is wrong with the install."""
    damage(monkeypatch, DAMAGED)
    # Another integration tried first and failed, which caches the empty package
    with pytest.raises(ImportError, match="cannot import name 'inject' from"):
        import_inject()
    assert sys.modules[DAMAGED].__file__ is None

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        otel.ensure_importable(import_inject)

    import_inject()
    assert Path(sys.modules[DAMAGED].__file__).is_relative_to(otel.VENDOR_DIR)
    # Searched last, so a module of the installed package keeps precedence
    assert sys.path[-1] == str(otel.VENDOR_DIR)
    assert (
        "OpenTelemetry package installed in Home Assistant is unusable" in caplog.text
    )
    assert "cannot import name 'inject'" in caplog.text


def import_context() -> None:
    """Import a subpackage from the top-level OpenTelemetry package."""
    from opentelemetry import context

    assert callable(context.attach)


def import_trace() -> None:
    """Import the trace module from the top-level OpenTelemetry package."""
    from opentelemetry import trace

    assert callable(trace.get_tracer)


@pytest.mark.parametrize(
    ("name", "probe"),
    [
        ("opentelemetry.context", import_context),
        ("opentelemetry.trace", import_trace),
    ],
)
def test_missing_top_level_subpackage_is_taken_from_the_bundled_copy(
    monkeypatch: pytest.MonkeyPatch, name: str, probe: Callable[[], object]
) -> None:
    """A top-level subpackage reported by its parent package is repaired too.

    Home Assistant gets "cannot import name 'context' from 'opentelemetry'"
    when the directory is gone, which names the package rather than the
    missing subpackage.
    """
    import opentelemetry

    for loaded in [
        module
        for module in sys.modules
        if module == name or module.startswith(f"{name}.")
    ]:
        monkeypatch.delitem(sys.modules, loaded)
    child = name.rpartition(".")[2]
    monkeypatch.delattr(opentelemetry, child, raising=False)
    monkeypatch.setattr(sys, "meta_path", [MissingSubpackage(name), *sys.meta_path])
    monkeypatch.setattr(sys, "path", list(sys.path))

    with pytest.raises(ImportError, match=f"cannot import name '{child}'"):
        probe()

    otel.ensure_importable(probe)

    assert Path(sys.modules[name].__file__).is_relative_to(otel.VENDOR_DIR)


def test_module_the_bundled_copy_needs_is_taken_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bundled propagate imports context, which may be damaged as well.

    Its package is forgotten too: the import that failed is the one of the
    package itself, so the module is loaded ahead of it.
    """
    import opentelemetry

    damage(monkeypatch, DAMAGED, "opentelemetry.context.context")
    monkeypatch.setattr(opentelemetry, "context", sys.modules["opentelemetry.context"])
    monkeypatch.delitem(sys.modules, "opentelemetry.context")

    otel.ensure_importable(import_inject)

    for name in (DAMAGED, "opentelemetry.context.context"):
        assert Path(sys.modules[name].__file__).is_relative_to(otel.VENDOR_DIR)
    # Bound on the package, as the import system does
    assert (
        sys.modules["opentelemetry.context"].context
        is sys.modules["opentelemetry.context.context"]
    )


@pytest.mark.parametrize(
    "message",
    [
        "No module named 'mistralai'",
        "cannot import name 'Mistral' from 'mistralai.client'",
        "No module named 'opentelemetry_extra.thing'",
    ],
)
def test_errors_outside_opentelemetry_are_raised(message: str) -> None:
    """Only OpenTelemetry is repaired; anything else is not this integration's."""

    def probe() -> None:
        raise ImportError(message)

    with pytest.raises(ImportError, match=message):
        otel.ensure_importable(probe)


def test_module_missing_from_the_bundled_copy_is_raised(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The copy helps with what it has, and admits what it does not."""
    monkeypatch.setattr(sys, "path", list(sys.path))

    def probe() -> None:
        raise ModuleNotFoundError(
            "No module named 'opentelemetry.not_bundled'",
            name="opentelemetry.not_bundled",
        )

    with (
        caplog.at_level(logging.WARNING, logger=LOGGER.name),
        pytest.raises(ModuleNotFoundError, match="not_bundled"),
    ):
        otel.ensure_importable(probe)

    assert "opentelemetry.not_bundled" not in sys.modules
    assert str(otel.VENDOR_DIR) in sys.path
    assert "runs on the bundled copy" not in caplog.text


def test_bundled_copy_has_what_the_sdk_loads() -> None:
    """The copy only helps when it has every module the SDK imports."""
    importlib.import_module("mistralai.client")

    # opentelemetry.semconv belongs to another package, which is not bundled
    loaded = [
        name
        for name, module in sys.modules.items()
        if name.startswith("opentelemetry.")
        and name.split(".")[1] != "semconv"
        and getattr(module, "__file__", None)
    ]
    assert loaded
    assert [name for name in loaded if otel._bundled_path(name) is None] == []


def test_integration_imports_with_a_damaged_package(tmp_path: Path) -> None:
    """Load the integration the way Home Assistant did after the incident."""
    script = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import importlib.machinery
        import sys

        damaged = "opentelemetry.propagate"


        class DamagedPackage(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname != damaged:
                    return None
                spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
                spec.submodule_search_locations = [path[0] + "/propagate"]
                return spec


        sys.meta_path.insert(0, DamagedPackage())
        try:
            from opentelemetry.propagate import extract
        except ImportError as err:
            print("before:", err)
        else:
            raise SystemExit("the damage was not simulated")

        importlib.import_module("custom_components.mistral_conversation")

        print("after:", sys.modules[damaged].__file__)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert (
        "before: cannot import name 'extract' from 'opentelemetry.propagate' "
        "(unknown location)"
    ) in completed.stdout
    after = completed.stdout.rpartition("after:")[2].strip()
    assert (
        Path(after) == otel.VENDOR_DIR / "opentelemetry" / "propagate" / "__init__.py"
    )
