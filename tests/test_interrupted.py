"""An error or Ctrl-C in the middle of a method that changes an object leaves the object as it was."""

import sys
import threading
import time

import numpy as np
import pytest

import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(400, 3)), rng.normal(size=(300, 3)) + 1


class Stop(BaseException):
    pass


def interrupted(call, line):
    """Run ``call`` and raise Stop at the ``line``-th executed line of the library; False if it has fewer lines."""
    count = 0

    def trace(frame, event, arg):
        nonlocal count
        if "sliced_transport" not in frame.f_code.co_filename:
            return None
        if event == "line":
            count += 1
            if count == line:
                raise Stop
        return trace

    before = sys.gettrace()
    sys.settrace(trace)
    try:
        call()
    except Stop:
        return True
    finally:
        sys.settrace(before)
    return False


def stream(quantile):
    out = st.SlicedStream(3, n_projections=4, estimator=quantile, rng=0)
    return out.update(X), out.twin().update(Y), lambda s: s.quantile(np.linspace(0.05, 0.95, 7))


def cdf_stream():
    out = st.CDFStream(3, 10.0, n_projections=20, rng=0)
    return out.update(X), out.twin().update(Y), lambda s: np.append(s._sums, s.mass)


CASES = {"kll": lambda: stream(st.KLL(k=64)), "reservoir": lambda: stream(st.Reservoir(50)),
         "cdf": cdf_stream}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("method", ["update", "merge"])
def test_interrupted_streams(name, method):
    """The state is that before the call or that after it, wherever the call stops."""
    line, stopped = 1, True
    while stopped:
        one, two, read = CASES[name]()
        before = read(one)
        stopped = interrupted(lambda: one.update(Y) if method == "update" else one.merge(two), line)
        done, other, _ = CASES[name]()
        after = read(done.update(Y) if method == "update" else done.merge(other))
        now = read(one)
        assert np.array_equal(now, before) or np.array_equal(now, after), line
        line = line + 1 if line < 40 else int(line * 1.3)
    assert line > 20


def test_interrupted_fits():
    maps = st.SliceMatchingMap(n_steps=20, rng=0).fit(X, X[:300] + 1)
    model = st.AmortizedOT(1.0, n_projections=5, rng=np.random.default_rng(0)).fit([(X[:30], Y[:20])])
    for fit, read in ((lambda: maps.fit(X, Y), lambda: maps.transform(X)),
                      (lambda: model.fit([(Y[:30], X[:20])]), lambda: model.plan(X[:30], Y[:20]))):
        before = read()
        for line in (30, 200, 800):
            assert interrupted(fit, line)
            assert np.array_equal(read(), before)


def test_first_jax_calls_from_several_threads(monkeypatch):
    """The results are registered in JAX once, also when several threads make the first call together."""
    jax = pytest.importorskip("jax")
    from sliced_transport.backends import _jax

    made, start = [], threading.Barrier(8)
    monkeypatch.setattr(_jax, "_PYTREES_REGISTERED", False)
    monkeypatch.setattr(_jax, "_register_dataclasses", lambda jax: time.sleep(0.05) or made.append(1))

    def call():
        start.wait()
        _jax._register_pytrees(jax)

    threads = [threading.Thread(target=call) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert made == [1]


def test_interrupted_second_fit_of_a_learned_slicer():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(30, 2)), rng.normal(size=(30, 2)) + 1
    left = [10**9]

    def ground_cost(x, y):
        left[0] -= 1
        if left[0] < 0:
            raise KeyboardInterrupt
        return ((x - y) ** 2).sum(-1)

    slicer = st.LearnedSlicer("linear", ground_cost=ground_cost, rng=0).fit([(X, Y)], n_steps=20)
    value, history = slicer.transport_cost(X, Y), slicer.history
    left[0] = 10
    with pytest.raises(KeyboardInterrupt):
        slicer.fit([(Y, X + 3)], n_steps=200, lr=0.5)
    left[0] = 10**9
    assert slicer.transport_cost(X, Y) == value and slicer.history is history
    assert not slicer.network.training and torch.is_grad_enabled()


def test_scrambled_sobol_points_in_threads_keep_the_warnings_on():
    import warnings
    from concurrent.futures import ThreadPoolExecutor

    X = np.random.default_rng(0).normal(size=(50, 20))
    Y = np.random.default_rng(1).normal(size=(50, 20)) * np.arange(1, 21)
    sampler, before = st.GaussianQMC(scramble=True), list(warnings.filters)
    with ThreadPoolExecutor(8) as pool:
        values = list(pool.map(lambda i: st.sliced_wasserstein(X, Y, sampler=sampler, n_projections=500, rng=i),
                               range(60)))
    assert warnings.filters == before and len(set(values)) == 60
