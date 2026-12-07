"""HLCM stratified path: calibrator strength and clip (lcm_utils._stratified_tract_weights, 2026-12-04).

Before this option the stratified counts used the shrunk tract weights without clip and strength
(effective strength about 1), while the score path applied both. stratified_strength true applies them.

Run from the repo root: PYTHONPATH=. python -m pytest scripts/testing/test_stratified_strength.py -q
"""
import numpy as np
import pandas as pd
import pytest

from lcm_utils import _hlcm_stratified_counts, _stratified_tract_weights

W = pd.Series({1: 1.5, 2: 1.0, 3: 0.3})


def test_off_keeps_the_weights():
    assert _stratified_tract_weights(W, {}, 2.5) is W
    assert _stratified_tract_weights(W, {"stratified_strength": False}, 2.5) is W


def test_on_clips_and_raises_to_the_strength():
    w = _stratified_tract_weights(W, {"stratified_strength": True, "clip": [0.5, 2.0]}, 2.5)
    assert w[1] == pytest.approx(1.5 ** 2.5)
    assert w[2] == pytest.approx(1.0)
    assert w[3] == pytest.approx(0.5 ** 2.5)          # clipped at 0.5 first


def test_strength_moves_the_tract_counts():
    # two tracts, equal model mass and capacity; tract 1 weight 1.5
    tracts = np.repeat([1, 2], 200)
    logs = np.zeros(400)
    w = pd.Series({1: 1.5, 2: 1.0})
    off, _ = _hlcm_stratified_counts(tracts, logs, _stratified_tract_weights(w, {}, 2.5), 100)
    on, _ = _hlcm_stratified_counts(
        tracts, logs, _stratified_tract_weights(w, {"stratified_strength": True}, 2.5), 100)
    assert off[1] == 60                                # 100 x 1.5 / 2.5
    assert on[1] == round(100 * 1.5 ** 2.5 / (1.5 ** 2.5 + 1))   # 73
    assert off.sum() == on.sum() == 100
