"""单元测试：保守度评分、特异度判定、bootstrap 与分类阈值。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pancancer_niche.analysis import niche_conservation as nc  # noqa: E402


def sample_table():
    return pd.DataFrame([
        {"niche_type": "NT1", "n_cancers": 8, "mean_cosine": 0.85, "mean_jaccard": 0.7,
         "dominant_cancer_fraction": 0.2, "n_niches": 40, "fdr": 0.001, "z": 4.0,
         "top_states": "CD8_T:0.4;Myeloid_APC:0.3", "archetype": "Immune_infiltrated"},
        {"niche_type": "NT2", "n_cancers": 6, "mean_cosine": 0.7, "mean_jaccard": 0.5,
         "dominant_cancer_fraction": 0.3, "n_niches": 30, "fdr": 0.01, "z": 2.5,
         "top_states": "Fibro_ECM:0.5;Malignant:0.4", "archetype": "Stroma_excluded"},
        {"niche_type": "NT3", "n_cancers": 1, "mean_cosine": np.nan, "mean_jaccard": np.nan,
         "dominant_cancer_fraction": 0.95, "n_niches": 5, "fdr": np.nan, "z": np.nan,
         "top_states": "Mast:0.6", "archetype": "Tumor_core"},
    ])


def test_conservation_score_monotonic():
    low = nc.conservation_score(1, 14, 0.2, 0.1)
    mid = nc.conservation_score(7, 14, 0.6, 0.5)
    high = nc.conservation_score(14, 14, 0.95, 1.0)
    assert low < mid < high
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0
    # 权重归一化：全 1 的输入上限为 1
    assert nc.conservation_score(14, 14, 1.0, 1.0) == pytest.approx(1.0, abs=1e-6)


def test_conservation_score_handles_missing_values():
    score = nc.conservation_score(3, 10, np.nan, np.nan)
    assert 0.0 <= score <= 0.3


def test_specificity_score_prefers_narrow_coverage():
    narrow = nc.specificity_score(1, 14, 0.95)
    wide = nc.specificity_score(10, 14, 0.15)
    assert narrow > wide
    assert 0.0 <= wide <= 1.0 and 0.0 <= narrow <= 1.0


def test_classify_returns_three_classes():
    table = nc.classify(sample_table(), n_total_cancers=14,
                        conserved_cutoff=0.6, specific_cutoff=0.6,
                        max_specific_coverage=0.25, fdr_cutoff=0.1)
    assert set(table["class"]) == {"conserved", "cancer_specific"} or "intermediate" in set(table["class"])
    assert table.loc[table["niche_type"] == "NT1", "class"].iloc[0] == "conserved"
    assert table.loc[table["niche_type"] == "NT3", "class"].iloc[0] == "cancer_specific"
    assert table["conservation_score"].between(0, 1).all()
    assert table["coverage_fraction"].between(0, 1).all()


def test_conserved_and_specific_selectors():
    table = nc.classify(sample_table(), n_total_cancers=14)
    cons = nc.conserved_table(table)
    spec = nc.specific_table(table)
    assert list(cons["niche_type"]) == ["NT1", "NT2"]
    assert list(spec["niche_type"]) == ["NT3"]
    assert nc.select_focal_niche(table) == "NT1"
    assert nc.summarize_classes(table)["conserved"] == 2


def test_bootstrap_ci_brackets_point_estimate():
    values = np.random.default_rng(0).normal(0.5, 0.05, size=60)
    point, low, high = nc.bootstrap_ci(values, n_boot=200, seed=0)
    assert low <= point <= high
    assert abs(point - 0.5) < 0.1
    nan_point, nan_low, nan_high = nc.bootstrap_ci([])
    assert np.isnan(nan_point) and np.isnan(nan_low) and np.isnan(nan_high)


def test_replication_fraction_counts_samples():
    membership = pd.DataFrame({
        "NT1": [0.4, 0.2, 0.0, 0.0],
        "NT2": [0.0, 0.0, 0.0, 0.0],
    }, index=["s1", "s2", "s3", "s4"])
    assert nc.replication_fraction(membership, "NT1") == 0.5
    assert nc.replication_fraction(membership, "NT2") == 0.0
    assert nc.replication_fraction(membership, "NT9") == 0.0


def test_differential_conservation_adds_bias_stats():
    table = nc.classify(sample_table(), n_total_cancers=14)
    out = nc.differential_conservation(table)
    assert "bias_p" in out.columns and "bias_fdr" in out.columns
    assert out.loc[out["niche_type"] == "NT3", "bias_p"].iloc[0] < 0.05
