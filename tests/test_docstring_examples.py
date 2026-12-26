# SPDX-License-Identifier: MIT
"""The examples of the docstrings run, and every public function and class has one."""

import doctest
import importlib
import pkgutil
import re

import pytest

import sliced_transport as st

MODULES = [st.__name__, *(module.name for module in pkgutil.walk_packages(st.__path__, st.__name__ + "."))]
NEED_TORCH = ["nonlinear", "slicer", "_slicer_network", "backends._torch"]


@pytest.mark.parametrize("name", MODULES)
def test_examples_run(name):
    if name.removeprefix(st.__name__ + ".") in NEED_TORCH:
        pytest.importorskip("torch")
    module = importlib.import_module(name)
    assert doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE).failed == 0


def test_every_public_name_has_an_example():
    section = re.compile(r"^ *Examples\n *-{8}\n(?:.*\n)*? *>>> ", flags=re.M)
    names = [name for name in st.__all__ if callable(getattr(st, name))]
    missing = [name for name in names if not section.search(getattr(st, name).__doc__ or "")]
    assert not missing, f"no Examples section: {', '.join(missing)}"
