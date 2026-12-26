# SPDX-License-Identifier: MIT
import amortized


def test_quick_run(tmp_path):
    results = amortized.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "amortized.png").exists()
    for r in results.values():
        assert r["predicted, objective, 5 iterations"]["L1 error"] < r["from zero, 5 iterations"]["L1 error"]
