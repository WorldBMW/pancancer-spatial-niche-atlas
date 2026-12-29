"""单元测试：跨癌种一致性判定（聚类、余弦/Jaccard、置换检验、分类）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pancancer_niche.analysis import annotation as ann  # noqa: E402
from pancancer_niche.analysis import crosscancer as cc  # noqa: E402

SHARED_A = {"CD8_T": 0.5, "Myeloid_APC": 0.3, "B_Plasma": 0.2}
SHARED_B = {"Fibro_ECM": 0.6, "Malignant": 0.4}


def _vector(spec, states, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    vec = np.array([spec.get(s, 0.0) for s in states], dtype=float)
    if noise:
        vec = np.clip(vec + rng.normal(0, noise, size=vec.shape), 0, None)
    total = vec.sum()
    return vec / total if total > 0 else vec


def synthetic_comp(states=None, seed=0):
    """3 个癌种：A/B 型共享、C 型为每个癌种专属的随机向量。"""
    states = states or ["CD8_T", "Myeloid_APC", "B_Plasma", "Fibro_ECM", "Malignant", "Endothelial"]
    rng = np.random.default_rng(seed)
    rows = []
    for cancer in ("BRCA", "LUAD", "LIHC"):
        for i in range(2):
            rows.append(dict({"cancer": cancer, "sample": "%s_s%d" % (cancer, i),
                              "niche_id": "%s_A%d" % (cancer, i)},
                             **dict(zip(states, _vector(SHARED_A, states, 0.02, seed=i)))))
            rows.append(dict({"cancer": cancer, "sample": "%s_s%d" % (cancer, i),
                              "niche_id": "%s_B%d" % (cancer, i)},
                             **dict(zip(states, _vector(SHARED_B, states, 0.02, seed=i + 10)))))
        rand = rng.dirichlet(np.ones(len(states)))
        rows.append(dict({"cancer": cancer, "sample": "%s_s0" % cancer,
                          "niche_id": "%s_C" % cancer}, **dict(zip(states, rand))))
    return pd.DataFrame(rows), states


def test_prepare_state_matrix_normalizes_rows():
    comp, states = synthetic_comp()
    matrix = cc.prepare_state_matrix(comp, state_cols=states)
    assert matrix.shape[0] == len(comp)
    assert np.allclose(matrix.sum(axis=1).values, 1.0)
    assert list(matrix.columns) == states
    cancers = cc.cancer_labels_from_index(matrix)
    assert set(cancers) == {"BRCA", "LUAD", "LIHC"}


def test_cosine_jaccard_and_fdr_helpers():
    assert cc.cosine([1, 0, 0], [1, 0, 0]) == 1.0
    assert cc.cosine([1, 0, 0], [0, 1, 0]) == 0.0
    assert cc.jaccard({"a", "b"}, {"a", "c"}) == 1 / 3
    fdr = cc.bh_fdr([0.01, 0.02, 0.5, np.nan])
    assert fdr[0] <= fdr[1] <= fdr[2] <= 1.0
    assert np.isnan(fdr[3])


def test_cluster_recovers_shared_niche_types():
    comp, states = synthetic_comp()
    matrix = cc.prepare_state_matrix(comp, state_cols=states)
    types = cc.cluster_niche_types(matrix, n_types=3, seed=0)
    assert len(types) == len(matrix)
    assert types.nunique() == 3
    # A 型与 B 型的样本内生态位必须落在不同类别
    idx_a = [i for i, v in enumerate(matrix.index.get_level_values("niche_id")) if v.endswith(("A0", "A1"))]
    idx_b = [i for i, v in enumerate(matrix.index.get_level_values("niche_id")) if v.endswith(("B0", "B1"))]
    assert len(set(types.values[idx_a])) == 1
    assert len(set(types.values[idx_b])) == 1
    assert types.values[idx_a[0]] != types.values[idx_b[0]]


def test_consistency_and_permutation_prefer_shared_types():
    comp, states = synthetic_comp(seed=3)
    res = cc.conservation_table(comp, n_types=3, n_perm=200, min_cancers=2,
                                min_cosine_conserved=0.6, seed=0, state_cols=states)
    table = res["table"]
    assert {"niche_type", "mean_cosine", "n_cancers", "z", "p"} .issubset(set(table.columns))
    assert table["mean_cosine"].max() > 0.9          # 共享型的癌种质心几乎重合
    best = table.sort_values("mean_cosine", ascending=False).iloc[0]
    assert best["n_cancers"] >= 2
    perm = res["permutation"].set_index("niche_type")
    assert perm.loc[best["niche_type"], "observed_cosine"] > perm.loc[best["niche_type"], "null_mean"]
    assert "initial_class" in table.columns
    assert (table["initial_class"] == "conserved").any()


def test_by_cancer_and_recurrence_tables():
    comp, states = synthetic_comp(seed=5)
    res = cc.conservation_table(comp, n_types=3, n_perm=50, seed=0, state_cols=states)
    by_cancer = res["by_cancer"]
    assert by_cancer.shape[0] == 3
    assert np.allclose(by_cancer.sum(axis=1).values, 1.0)
    rec = cc.niche_type_recurrence(res["state_matrix"], res["types"])
    assert rec["n_cancers_present"].max() >= 2
    profile = cc.shared_state_profile(res["state_matrix"], res["types"])
    assert profile.shape[1] == len(states)


def test_match_archetype_identifies_tls_like():
    states = ann.canonical_states()
    vec = pd.Series(_vector({"B_Plasma": 1.0, "CD4_T": 0.8, "CD8_T": 0.6, "Fibro_Inflam": 0.5},
                            states), index=states)
    name, similarity = ann.match_archetype(vec)
    assert name == "TLS_like"
    assert 0.9 <= similarity <= 1.0
