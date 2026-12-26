# SPDX-License-Identifier: MIT
"""Functions that pass their ``**kw`` to another function: full signatures in ``help``, and errors for unknown names.

Also :func:`user_line`, for warnings, :func:`all_or_nothing`, for methods that change an object, and
:func:`positive_int`, for sizes.
"""

from __future__ import annotations

import copy
import difflib
import functools
import inspect
import sys
from collections.abc import Callable
from typing import TypeVar

_Method = TypeVar("_Method", bound=Callable)

_OTHER_NAMES = {"seed": "rng", "random_state": "rng", "generator": "rng", "key": "rng", "L": "n_projections",
                "n_slices": "n_projections", "projections": "theta", "directions": "theta", "reduction": "reduce",
                "p": "cost", "weights": "a", "u_weights": "a", "v_weights": "b", "reg": "reg_m",
                "metric": "ground_cost", "numItermax": "max_iter", "n_samples": "",
                **dict.fromkeys(("num_projections", "n_proj", "num_proj", "n_directions", "n_slice"), "n_projections")}
_PLANS = {"sliced_partial_ot": "for a plan, use lifted_partial_ot", "lifted_partial_ot": "it always returns the plan",
          "sliced_unbalanced_ot": "for a plan, use lifted_unbalanced_ot",
          "lifted_unbalanced_ot": "it always returns the plan", "sliced_plan": "it always returns the plan",
          "lifted_sliced_ot": "it always returns the plan", "lifted_gromov_wasserstein": "it always returns the plan",
          "stream_sliced_wasserstein": "for a plan, use stream_sliced_plan"}
_ELSEWHERE = {"return_plan": "for a transport plan, use min_swgg, expected_sliced_transport or sliced_plan",
              "log": "for the cost of each projection, use sliced_cost_details"}


def unknown_option(function, name, allowed):
    """The TypeError for an option ``name`` that is not in ``allowed``, with a suggestion if there is a likely one."""
    close = [_OTHER_NAMES[name]] if name in _OTHER_NAMES else difflib.get_close_matches(name, allowed, n=1)
    if name == "return_plan" and function in _PLANS:
        hint = _PLANS[function]
    elif name in _ELSEWHERE and not function.startswith("solve_"):
        hint = _ELSEWHERE[name]
    elif close and close[0] in allowed:
        hint = f"did you mean {close[0]!r}?"
    else:
        hint = f"the options are {', '.join(sorted(allowed))}"
    return TypeError(f"{function}() got an unexpected keyword argument {name!r}: {hint}")


def user_line() -> int:
    """``stacklevel`` of a warning so that it shows the line of the user, not of PST or of a library that calls it."""
    frame, level, inner = sys._getframe(1), 1, (__name__.split(".")[0], "numpy", "torch", "jax", "contextlib")
    while frame.f_back is not None and (frame.f_globals.get("__name__") or "").split(".")[0] in inner:
        frame, level = frame.f_back, level + 1
    return level


def checks_options(function: _Method, allowed=None, without=()) -> _Method:
    """Decorator: an unknown option raises the error of :func:`unknown_option`, with a suggestion."""
    allowed = set(inspect.signature(function).parameters) if allowed is None else allowed

    @functools.wraps(function)
    def call(*args, **kw):
        for name in kw:
            if name not in allowed and name not in without:
                raise unknown_option(function.__name__, name, allowed)
        return function(*args, **kw)

    call.__code__ = call.__code__.replace(co_name=function.__name__)
    return call


def takes_options_of(target: Callable, *without: str) -> Callable[[_Method], _Method]:
    """Decorator of a function that passes ``**kw`` to ``target``: checks the names and completes the signature.

    The options ``without`` are not listed; they still reach the function, which refuses them with its own message.
    """
    keyword, rest = inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_KEYWORD

    def decorate(function):
        signature = inspect.signature(function)
        own = [p for p in signature.parameters.values() if p.kind is not rest]
        names = {p.name for p in own}
        added = [p for p in inspect.signature(target).parameters.values()
                 if p.kind is keyword and p.name not in names and p.name not in without]
        call = checks_options(function, names | {p.name for p in added}, without)
        call.__signature__ = signature.replace(parameters=own + added)
        return call

    return decorate


def all_or_nothing(method: _Method) -> _Method:
    """Decorator of a method that changes its object: an error or Ctrl-C in the middle leaves the object as it was.

    The method works on a shallow copy, whose attributes are stored at the end.
    """
    @functools.wraps(method)
    def run(self, *args, **kw):
        new = copy.copy(self)
        if hasattr(self, "summary"):
            new.summary = copy.copy(self.summary)
        method(new, *args, **kw)
        vars(self).update(vars(new))
        return self

    return run


def positive_int(value, name):
    """``value`` as an int, or an error if it is not an integer >= 1."""
    if int(value) != value or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value}")
    return int(value)
