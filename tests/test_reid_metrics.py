"""CMC / mAP ranking metric: perfect and worst-case rankings, and galleries smaller than the top-k list."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lsfu_reid.metrics.reid import evaluate_rank


def test_perfect_ranking_gives_full_rank1_and_map():
    feats = torch.eye(3)
    pids = np.array([0, 1, 2])
    out = evaluate_rank(feats, pids, np.array([1, 1, 1]), feats, pids, np.array([2, 2, 2]))
    assert out["Rank-1"] == pytest.approx(100.0)
    assert out["mAP"] == pytest.approx(100.0)


def test_gallery_smaller_than_the_largest_rank_does_not_crash():
    feats = torch.eye(2)
    pids = np.array([0, 1])
    out = evaluate_rank(feats, pids, np.array([1, 1]), feats, pids, np.array([2, 2]))
    assert out["Rank-10"] == pytest.approx(100.0)
    assert out["Rank-5"] == pytest.approx(100.0)


def test_wrong_top_match_scores_zero_at_rank1_and_full_at_rank2():
    # Each query's correct identity sits second in the ranking, so Rank-1 is 0 and Rank-2 is 100.
    q = torch.eye(2)
    g = torch.eye(2)
    out = evaluate_rank(
        q, np.array([0, 1]), np.array([1, 1]),
        g, np.array([1, 0]), np.array([2, 2]),
        ranks=(1, 2),
    )
    assert out["Rank-1"] == pytest.approx(0.0)
    assert out["Rank-2"] == pytest.approx(100.0)
    assert out["mAP"] == pytest.approx(50.0)


def test_same_camera_gallery_images_are_excluded():
    # The only same-identity gallery image shares the query's camera, so it is removed and no query is scored.
    feats = torch.eye(2)
    out = evaluate_rank(
        feats, np.array([0, 1]), np.array([1, 1]),
        feats, np.array([0, 1]), np.array([1, 1]),
    )
    assert out["mAP"] == pytest.approx(0.0)
    assert out["Rank-1"] == pytest.approx(0.0)


def test_metrics_are_bounded_between_zero_and_one_hundred():
    gen = torch.Generator().manual_seed(0)
    q = torch.rand(20, 8, generator=gen)
    g = torch.rand(30, 8, generator=gen)
    qp = np.arange(20) % 5
    gp = np.arange(30) % 5
    out = evaluate_rank(q, qp, np.arange(20) % 2, g, gp, (np.arange(30) % 2) + 2)
    for key, value in out.items():
        if isinstance(value, float):  # skip list-valued entries such as the full CMC curve
            assert 0.0 <= value <= 100.0, key
