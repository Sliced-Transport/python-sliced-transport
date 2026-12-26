# SPDX-License-Identifier: MIT
"""Fast checks of the generator example: ``pytest test_sw_generative.py``."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sw_generative as G


def test_training_reduces_the_loss_and_makes_images(tmp_path):
    losses, pictures = G.main(quick=True, out=tmp_path)
    assert losses[-10:].mean() < 0.2 * losses[0]
    assert list(pictures) == [0, 20, 50, 100]
    assert all(p.shape == (40, 64) and p.min() >= 0 and p.max() <= 1 for p in pictures.values())
    assert not np.allclose(pictures[0], pictures[100])
    assert (tmp_path / "samples.png").exists() and (tmp_path / "training.png").exists()
