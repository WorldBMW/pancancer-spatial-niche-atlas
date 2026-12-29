"""04 空间生态位图谱构建：反卷积/标志打分 → 空间邻域组成 → 候选生态位 → 样本级生态位组成表。

运行::

    python scripts/04_niche_atlas.py --dataset 10x_visium_breast_blockA
    python scripts/04_niche_atlas.py --dataset GSE346380_cosmx_luad --max-cells 3000
    python scripts/04_niche_atlas.py --dataset 10x_xenium_breast_rep1 --reference data/processed/atlas/pancancer_atlas_annotated_pancan.h5ad
    python scripts/04_niche_atlas.py            # 所有已下载的空间数据集

输入
    data/raw/<dataset>/（Visium 目录或 GEO 补充文件；CosMx exprMat+metadata；Xenium matrix+cells.csv）
输出（每个数据集）
    results/tables/niche_atlas_<dataset>.tsv        样本内候选生态位的状态组成（05 的输入）
    results/tables/niche_spot_table_<dataset>.tsv   斑点/细胞级生态位与空间域
    results/tables/spatial_domain_markers_<dataset>.tsv
    data/processed/spatial/<dataset>_<sample>_expr.npz  基因×观测 log 表达（06 的输入）
    results/figures/niche_map_<dataset>.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import bootstrap  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402


def load_visium_samples(raw_dir: Path, log):
    from pancancer_niche.data import spatial as spmod

    units = spmod.discover_visium_units(raw_dir)
    out = []
    for name, unit in sorted(units.items()):
        try:
            sample = spmod.load_visium_unit(unit)
        except Exception as exc:  # noqa: BLE001
            log.warning("Visium 样本 %s 读取失败: %s", name, exc)
            continue
        out.append((name, sample))
    return out


def load_xenium_samples(raw_dir: Path, log):
    from pancancer_niche.data import spatial as spmod

    mat, genes, cells = spmod.load_xenium_matrix(raw_dir)
    coords = np.column_stack([np.arange(len(cells), dtype=float), np.zeros(len(cells))])
    cluster = None
    try:
        cells_df = spmod.load_xenium_cells(raw_dir).set_index("cell_id").reindex(cells)
        if {"x", "y"}.issubset(cells_df.columns):
            xy = cells_df[["x", "y"]].apply(pd.to_numeric, errors="coerce")
            if xy.notna().any().all():
                coords = xy.fillna(0.0).values.astype(float)
        if "cluster" in cells_df.columns:
            cluster = cells_df["cluster"].values
    except Exception as exc:  # noqa: BLE001
        log.warning("Xenium cells.csv 未找到或无坐标（%s），改用顺序坐标", exc)
    sample = {"counts": sp.csr_matrix(mat), "genes": genes, "barcodes": cells,
              "coords": coords, "official_cluster": cluster}
    return [("xenium_sample", sample)]


def load_cosmx_samples(raw_dir: Path, log):
    """CosMx 按 FOV 拆成多个样本（不同视野对应不同组织区域，可作为样本级复现证据）。"""
    from pancancer_niche.data import spatial as spmod

    sample = spmod.load_cosmx(raw_dir)
    fov = sample.get("fov")
    if fov is None:
        return [("cosmx_sample", sample)]
    fovs = list(pd.unique(fov))
    if len(fovs) <= 1:
        return [("cosmx_sample", sample)]
    out = []
    for value in fovs:
        mask = np.flatnonzero(fov == value)
        sub = {"counts": sample["counts"][mask], "genes": sample["genes"],
               "barcodes": np.asarray(sample["cells"])[mask].astype(str),
               "coords": np.asarray(sample["coords"])[mask]}
        out.append(("fov_%s" % value, sub))
    log.info("CosMx 按 FOV 拆分为 %d 个样本", len(out))
    return out


def build_reference_from_adata(adata, n_markers: int = 50, state_key: str = "state"):
    """从已载入的 AnnData 构建 状态×基因 参考矩阵（使用 counts 层）。

    逐状态 materialize（内存安全）：counts[mask].toarray().mean(0) 与全量 dense
    后再切片的 mean 在数值上完全一致（同一数组、同一运算顺序），但峰值内存从
    O(n_cells*n_genes) 降到 O(max_state_cells*n_genes)。
    """
    if state_key not in adata.obs.columns:
        raise ValueError("adata 缺少 '%s' 注释，请先运行 03_unified_annotation.py" % state_key)
    counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
    states = adata.obs[state_key].astype(str).values
    genes = [str(g) for g in adata.var_names]
    rows, names = [], []
    for state in pd.unique(states):
        sub = counts[states == state]
        dense_state = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
        rows.append(dense_state.mean(axis=0))
        names.append(state)
    ref = pd.DataFrame(np.vstack(rows), index=names, columns=genes)
    if n_markers:
        spec = ref.div(ref.mean(axis=0) + 1e-9, axis=1)
        top = spec.mean(axis=0).sort_values(ascending=False).index[: n_markers * len(names)]
        ref = ref[list(top)]
    return ref


def build_reference_from_h5ad(h5ad_path, n_markers: int = 50, state_key: str = "state"):
    """从注释后的单细胞 h5ad 构建参考矩阵（使用 counts 层）。"""
    import anndata as ad

    adata = ad.read_h5ad(h5ad_path)
    return build_reference_from_adata(adata, n_markers=n_markers, state_key=state_key)


def load_reference_matrix(npz_path):
    """加载本地预计算的最终参考矩阵（标志基因已选定，float64）。

    与 build_reference_from_h5ad 的输出同构（index=状态, columns=基因名），
    供 LOO 在不传输 4.67GB atlas 的情况下得到逐字节等价的参考。
    """
    d = np.load(npz_path, allow_pickle=True)
    return pd.DataFrame(d["matrix"].astype(np.float64),
                        index=[str(s) for s in d["states"]],
                        columns=[str(g) for g in d["genes"]])


def main() -> int:
    ap = argparse.ArgumentParser(description="空间生态位图谱")
    ap.add_argument("--dataset", nargs="*", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-cells", type=int, default=20000, help="单个样本最多使用的斑点/细胞数")
    ap.add_argument("--min-cells", type=int, default=None)
    ap.add_argument("--k", type=int, default=None, help="空间邻域大小")
    ap.add_argument("--n-clusters", type=int, default=None, help="样本内候选生态位数")
    ap.add_argument("--reference", default=None, help="注释后的单细胞 h5ad（给了就走 NNLS 反卷积）")
    ap.add_argument("--reference-matrix", default=None,
                    help="本地预计算的最终参考矩阵 npz（--reference 的轻量替代，LOO 用）")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    config, log = bootstrap("04_niche_atlas")
    from pancancer_niche.analysis import annotation as ann
    from pancancer_niche.data import spatial as spmod
    from pancancer_niche.io_utils import safe_name, write_table
    from pancancer_niche.logging_utils import record_run
    from pancancer_niche.reporting import figures

    seed = config.get("project.seed", 0)
    records = config.select(ids=args.dataset)
    if args.dataset is None:
        records = config.spatial_records()
    if not records:
        log.error("没有匹配的空间数据集记录")
        return 1

    ref = None
    if args.reference:
        ref_path = Path(args.reference)
        if not ref_path.is_absolute():
            ref_path = config.root / ref_path
        ref = build_reference_from_h5ad(ref_path,
                                       n_markers=config.get("spatial.deconvolution.n_markers_per_state", 50))
        log.info("参考矩阵: %d 状态 × %d 基因", *ref.shape)
    elif args.reference_matrix:
        mat_path = Path(args.reference_matrix)
        if not mat_path.is_absolute():
            mat_path = config.root / mat_path
        ref = load_reference_matrix(mat_path)
        log.info("加载预计算参考矩阵: %d 状态 × %d 基因", *ref.shape)

    min_cells = args.min_cells or config.get("spatial.platform.min_cells_per_sample", 100)
    tables = config.results_dir("tables")
    spot_dir = config.spatial_processed_dir()
    all_spot_tables, all_comp_tables, marker_rows = [], [], []

    for rec in records:
        dataset = rec["id"]
        cancer = rec.get("cancer", "UNKNOWN")
        platform = rec.get("platform", "visium")
        raw_root = config.raw_dir() / dataset
        if not raw_root.exists():
            log.warning("%s 未下载，跳过（01_fetch_data.py --dataset %s）", dataset, dataset)
            continue

        try:
            if platform == "visium":
                samples = load_visium_samples(raw_root, log)
            elif platform == "xenium":
                samples = load_xenium_samples(raw_root, log)
            elif platform == "cosmx":
                samples = load_cosmx_samples(raw_root, log)
            else:
                log.warning("%s 平台 %s 尚未支持", dataset, platform)
                continue
        except Exception as exc:  # noqa: BLE001
            log.error("%s 读取失败: %s", dataset, exc)
            continue
        if not samples:
            log.warning("%s 未识别到可用的空间样本", dataset)
            continue
        if args.max_samples:
            samples = samples[: args.max_samples]
        log.info("%s: %d 个样本（%s）", dataset, len(samples), platform)

        k = args.k or (config.get("spatial.platform.%s_k" % platform)
                       or config.get("spatial.platform.visium_spot_neighbors", 6))
        n_clusters = args.n_clusters or config.get("niche.n_clusters", 8)

        for name, sample in samples:
            counts = sample["counts"]
            genes = [str(g) for g in sample["genes"]]
            obs_ids = (np.asarray(sample["barcodes"]).astype(str) if "barcodes" in sample
                       else np.arange(counts.shape[0]).astype(str))
            if counts.shape[0] > args.max_cells:
                rng = np.random.default_rng(seed)
                idx = np.sort(rng.choice(counts.shape[0], args.max_cells, replace=False))
                counts = counts[idx]
                coords = np.asarray(sample["coords"], dtype=float)[idx]
                obs_ids = obs_ids[idx]
                log.info("  %s 下采样到 %d 个观测", name, counts.shape[0])
            else:
                coords = np.asarray(sample["coords"], dtype=float)
            if counts.shape[0] < min_cells:
                log.warning("  %s 观测数 %d 低于阈值 %d，跳过", name, counts.shape[0], min_cells)
                continue

            # 1) 状态组成：有单细胞参考走 NNLS，否则用统一标志基因打分
            if ref is not None:
                try:
                    comp = spmod.deconvolve_nnls(counts, genes, ref,
                                                 min_genes=config.get("spatial.deconvolution.min_common_genes", 20))
                except ValueError as exc:
                    log.warning("  %s 反卷积失败（%s），改用标志基因打分", name, exc)
                    comp = spmod.assign_states_by_markers(counts, genes, ann.STATE_SIGNATURES,
                                                          min_genes=config.get("annotation.min_marker_genes", 3))
            else:
                comp = spmod.assign_states_by_markers(counts, genes, ann.STATE_SIGNATURES,
                                                      min_genes=config.get("annotation.min_marker_genes", 3))
            comp = comp.reindex(columns=[s for s in ann.canonical_states() if s in comp.columns])
            dominant = comp.idxmax(axis=1).values

            # 2) 空间邻域组成 → 候选生态位
            knn = spmod.spatial_knn(coords, k=k)
            nb = spmod.neighborhood_composition(dominant, knn, state_names=list(comp.columns))
            niche = spmod.cluster_neighborhoods(nb, n_clusters=n_clusters, seed=seed)

            # 3) 空间域（用状态组成做特征，邻域平滑后聚类）
            domains = spmod.spatial_domains(coords, comp.values,
                                            n_domains=config.get("spatial.domains.n_domains", 8),
                                            n_pcs=config.get("spatial.domains.n_pcs", 15),
                                            smooth_rounds=config.get("spatial.domains.smooth_rounds", 2),
                                            k=config.get("spatial.domains.k", 6), seed=seed)

            total = np.asarray(counts.sum(axis=1)).ravel()
            safe = safe_name(name)
            log.info("  %s: %d 观测 × %d 基因 / %d 个候选生态位", name, counts.shape[0], len(genes),
                     len(pd.unique(niche)))

            # 4) 生态位组成表（05 的输入）
            comp_df = pd.DataFrame(comp.values, columns=list(comp.columns))
            comp_df["niche_id"] = ["%s_N%d" % (safe, n) for n in niche]
            local = comp_df.groupby("niche_id")[list(comp.columns)].mean()
            local["n_obs"] = comp_df.groupby("niche_id").size()
            local["cancer"] = cancer
            local["sample"] = "%s_%s" % (dataset, safe)
            local["platform"] = platform
            local["dataset"] = dataset
            local["top_states"] = [ann.describe_niche(row.drop(labels=["n_obs"], errors="ignore"))
                                   for _, row in local[list(comp.columns)].iterrows()]
            local["archetype"] = [ann.match_archetype(row)[0] for _, row in local[list(comp.columns)].iterrows()]
            all_comp_tables.append(local.reset_index())

            # 5) 斑点级表 + 表达矩阵（06 的输入）
            spots = pd.DataFrame({
                "dataset": dataset, "cancer": cancer, "platform": platform, "sample": "%s_%s" % (dataset, safe),
                "obs_id": obs_ids,
                "x": coords[:, 0], "y": coords[:, 1],
                "dominant_state": dominant, "niche_id": ["%s_N%d" % (safe, n) for n in niche],
                "domain": domains, "n_counts": total,
            })
            all_spot_tables.append(spots)

            norm = spmod.normalize_counts(counts, target_sum=1e4, log=True)
            # tag suffix isolates per-run caches so parallel LOO rounds never
            # race on the same npz (content is identical, but concurrent zip
            # writes can corrupt the container; this is also harmless for 06,
            # which only runs on the untagged baseline path downstream).
            _tag_suffix = ("_" + args.tag) if args.tag else ""
            np.savez_compressed(spot_dir / ("%s_%s%s_expr.npz" % (dataset, safe, _tag_suffix)),
                                genes=np.array(genes), matrix=norm.T.astype("float32"),
                                obs_id=np.array(spots["obs_id"].astype(str)))

            markers = spmod.domain_marker_genes(norm, genes, domains, top_n=8)
            for domain, glist in markers.items():
                marker_rows.append({"dataset": dataset, "sample": "%s_%s" % (dataset, safe),
                                    "domain": domain, "marker_genes": ",".join(glist)})

    if not all_comp_tables:
        log.error("没有生成任何生态位组成表，请检查数据是否已下载且格式正确")
        return 1

    atlas_table = pd.concat(all_comp_tables, ignore_index=True)
    spot_table = pd.concat(all_spot_tables, ignore_index=True)
    tag = args.tag or "_".join(sorted(atlas_table["dataset"].unique()))
    atlas_table.to_csv(tables / ("niche_atlas_%s.tsv" % tag), sep="\t", index=False)
    spot_table.to_csv(tables / ("niche_spot_table_%s.tsv" % tag), sep="\t", index=False)
    if marker_rows:
        write_table(marker_rows, tables / ("spatial_domain_markers_%s.tsv" % tag))

    log.info("生态位表: %d 行 / %d 个数据集 / %d 个癌种", len(atlas_table),
             atlas_table["dataset"].nunique(), atlas_table["cancer"].nunique())
    log.info("各癌种候选生态位数:\n%s", atlas_table.groupby("cancer").size().to_string())

    state_cols = [c for c in ann.canonical_states() if c in atlas_table.columns]
    figures.plot_niche_map(spot_table, config.results_dir("figures") / ("niche_map_%s" % tag),
                           niche_col="niche_id")
    figures.plot_composition_heatmap(
        atlas_table.set_index("niche_id")[state_cols].head(30),
        config.results_dir("figures") / ("niche_composition_%s" % tag),
        title="candidate niche composition (%s)" % tag)

    record_run(config.log_dir(), "04_niche_atlas",
               {"datasets": sorted(atlas_table["dataset"].unique().tolist()),
                "n_niches": int(len(atlas_table)), "n_obs": int(len(spot_table)),
                "cancers": sorted(atlas_table["cancer"].unique().tolist()),
                "reference": args.reference, "k": k, "n_clusters": n_clusters,
                "atlas_table": str(tables / ("niche_atlas_%s.tsv" % tag))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
