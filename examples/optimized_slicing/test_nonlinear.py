# SPDX-License-Identifier: MIT
import nonlinear


def test_quick_run(tmp_path):
    results = nonlinear.main(["--quick", "--out", str(tmp_path), "--device", "cpu"])
    assert (tmp_path / "nonlinear.png").exists()
    for row in results.values():
        assert all(0 < share <= 1 + 1e-4 for share, *_ in row.values())
        assert row["nonlinear OSW, net"][0] >= row["OSW"][0] * 0.98
    assert results["circle and center"]["nonlinear OSW, net"][0] > 2 * results["circle and center"]["OSW"][0]
