"""11 功能状态方差分解：生态位型定义组成，却解释不了同一型内的功能状态。

对每个 spot 计算三组功能读出（CD8 效应、IFN-γ 反应、TGF-β/肌成纤维），抗原则是
「样本内标准化后，生态位型能解释多少残差方差」；与组成型读出（CD8 比例、肌成纤维比例）
用同一统计量对照。组成被型决定，功能状态在同一型内仍大幅波动。

运行::

    python scripts/11_functional_variance.py
    python scripts/11_functional_variance.py --permutations 1000

输出
    results/tables/functional_variance_decomposition.tsv   各读出/平台/层面的样本内 R² 与置换检验
    results/tables/functional_spread_by_type.tsv           按生态位型的功能读出分布与 90/10 分位比
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TAG = "10x_xenium_breast_rep1_GSE346380_cosmx_luad_GSE348495_cosmx_crc_GSE352711_visium_tnbc"

READOUTS = {
    "CD8 effector": ["CD8A", "GZMB", "PRF1"],
    "IFN-gamma response": ["IFNG", "CXCL9", "CXCL10", "IDO1"],
    "TGF-beta/myofibroblast": ["TGFB1", "COL1A1", "POSTN", "FAP"],
}
COMPOSITION_READOUTS = {
    "CD8 fraction (composition)": ["CD8_T", "CD8_Exhausted"],
    "Myofibroblast fraction (composition)": ["Fibro_Myo", "Fibro_ECM"],
}


def within_sample_z(frame: pd.DataFrame) -> np.ndarray:
    stats = frame.groupby("sample")["value"].agg(["mean", "std"])
    sd = stats["std"].replace(0, np.nan)
    z = (frame["value"] - frame["sample"].map(stats["mean"])) / frame["sample"].map(sd)
    return z.fillna(0.0).values


def explained_share(z: np.ndarray, niche_type: np.ndarray) -> float:
    """样本内标准化后，生态位型解释的方差份额（单因素 ANOVA）。"""
    frame = pd.DataFrame({"z": z, "t": niche_type})
    means = frame.groupby("t")["z"].transform("mean")
    ss_total = float((frame["z"] ** 2).sum())
    ss_within = float(((frame["z"] - means) ** 2).sum())
    return 1.0 - ss_within / max(ss_total, 1e-12)


def permutation_p(z: np.ndarray, sample: np.ndarray, niche_type: np.ndarray,
                  observed: float, rng: np.random.Generator, n_perm: int) -> tuple:
    frame = pd.DataFrame({"t": niche_type, "s": sample})
    null = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = frame["t"].values.copy()
        for _, idx in frame.groupby("s").indices.items():
            shuffled[idx] = rng.permutation(shuffled[idx])
        null[i] = explained_share(z, shuffled)
    return float(np.median(null)), float((np.sum(null >= observed) + 1) / (n_perm + 1))


def load_spot_expression(config, log) -> pd.DataFrame:
    tables = config.results_dir("tables")
    spots = pd.read_csv(tables / ("niche_spot_table_%s.tsv" % TAG), sep="\t",
                        usecols=["cancer", "platform", "sample", "obs_id", "niche_id"])
    types = pd.read_csv(tables / ("niche_id_to_type_%s.tsv" % TAG), sep="\t")
    spots = spots.merge(types[["niche_id", "niche_type"]], on="niche_id", how="left")
    log.info("spot 表 %d 行，%d 个样本，%d 个生态位", len(spots), spots["sample"].nunique(), spots["niche_id"].nunique())

    rows = []
    for path in sorted((config.processed_dir() / "spatial").glob("*expr.npz")):
        sample = path.name.replace("_expr.npz", "")
        meta = spots[spots["sample"] == sample]
        if meta.empty:
            log.warning("%s 无对应 spot 记录，跳过", path.name)
            continue
        blob = np.load(path, allow_pickle=True)
        genes = pd.Index(blob["genes"].astype(str))
        obs = pd.Index(blob["obs_id"].astype(str))
        matrix = blob["matrix"].astype(np.float64)
        order = meta.drop_duplicates("obs_id").set_index("obs_id").reindex(obs)
        for name, members in READOUTS.items():
            present = [g for g in members if g in genes]
            if len(present) < max(2, len(members) - 1):
                continue
            sub = matrix[[int(np.where(genes == g)[0][0]) for g in present], :]
            z = (sub - sub.mean(axis=1, keepdims=True)) / np.maximum(sub.std(axis=1, keepdims=True), 1e-9)
            rows.append(pd.DataFrame({"readout": name, "value": z.mean(axis=0), "sample": sample,
                                      "niche_id": order["niche_id"].values,
                                      "platform": order["platform"].values,
                                      "cancer": order["cancer"].values,
                                      "niche_type": order["niche_type"].values}))
    return pd.concat(rows, ignore_index=True), types


def composition_frame(config, types) -> pd.DataFrame:
    atlas = pd.read_csv(config.results_dir("tables") / ("niche_atlas_%s.tsv" % TAG), sep="\t")
    if "niche_type" not in atlas.columns:
        atlas = atlas.merge(types[["niche_id", "niche_type"]], on="niche_id", how="left")
    rows = []
    for name, states in COMPOSITION_READOUTS.items():
        rows.append(pd.DataFrame({"readout": name, "value": atlas[states].sum(axis=1),
                                  "sample": atlas["sample"].values, "platform": atlas["platform"].values,
                                  "cancer": atlas["cancer"].values, "niche_type": atlas["niche_type"].values}))
    return pd.concat(rows, ignore_index=True)


def spread_by_type(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (readout, niche_type), grp in frame.groupby(["readout", "niche_type"]):
        q10, q90 = np.percentile(grp["value"], [10, 90])
        rows.append({"readout": readout, "niche_type": niche_type, "n": int(len(grp)),
                     "mean": float(grp["value"].mean()), "sd": float(grp["value"].std(ddof=1)),
                     "p10": float(q10), "p90": float(q90),
                     "p90_p10_ratio": float(q90 / q10) if q10 > 0 else np.nan})
    return pd.DataFrame(rows).sort_values(["readout", "niche_type"])


def summarise(frame: pd.DataFrame, level: str, rng, n_perm: int) -> list:
    out = []
    for readout, grp in frame.groupby("readout"):
        z = within_sample_z(grp)
        observed = explained_share(z, grp["niche_type"].values)
        null_med, p = permutation_p(z, grp["sample"].values, grp["niche_type"].values, observed, rng, n_perm)
        out.append({"level": level, "readout": readout, "platform": "all", "n": len(grp),
                    "n_samples": grp["sample"].nunique(), "r2_within_sample": observed,
                    "null_median": null_med, "p_permutation": p})
        if level.startswith("gene"):
            for platform, sub in grp.groupby("platform"):
                if sub["sample"].nunique() < 2:
                    continue
                zs = within_sample_z(sub)
                obs = explained_share(zs, sub["niche_type"].values)
                nm, pp = permutation_p(zs, sub["sample"].values, sub["niche_type"].values, obs, rng, n_perm)
                out.append({"level": level, "readout": readout, "platform": platform, "n": len(sub),
                            "n_samples": sub["sample"].nunique(), "r2_within_sample": obs,
                            "null_median": nm, "p_permutation": pp})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="功能状态方差分解")
    ap.add_argument("--permutations", type=int, default=1000)
    args = ap.parse_args()

    cfg, log = bootstrap("11_functional_variance")
    from pancancer_niche.io_utils import write_table

    spots, types = load_spot_expression(cfg, log)
    under = spots.dropna(subset=["niche_type"])
    comp = composition_frame(cfg, types)
    log.info("功能读出 %d 行（有型的 %d 行）；组成读出 %d 行", len(spots), len(under), len(comp))

    rng = np.random.default_rng(cfg.get("project.seed", 0))
    rows = summarise(under, "gene expression (spots)", rng, args.permutations)

    niche_level = (under.groupby(["readout", "sample", "niche_id", "platform", "cancer", "niche_type"], as_index=False)
                   .agg(value=("value", "mean"), n_spots=("value", "size")))
    rows += summarise(niche_level, "gene expression (niche means)", rng, args.permutations)
    rows += summarise(comp.dropna(subset=["niche_type"]), "composition (niches)", rng, args.permutations)
    table = pd.DataFrame(rows).round(4)
    write_table(table.to_dict("records"), cfg.results_dir("tables") / "functional_variance_decomposition.tsv")
    write_table(spread_by_type(under).round(4).to_dict("records"),
                cfg.results_dir("tables") / "functional_spread_by_type.tsv")
    write_table(spread_by_type(niche_level).round(4).to_dict("records"),
                cfg.results_dir("tables") / "functional_spread_by_type_niche_level.tsv")
    log.info("样本内方差被生态位型解释的份额:\n%s",
             table[table["platform"] == "all"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
