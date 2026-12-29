# pancancer-spatial-niche-atlas

Analysis code for the study *Conserved tumour microenvironment niches defined by Visium replicate on CosMx and Xenium imaging platforms but yield limited incremental prognostic value: a three-cancer cross-dataset comparison*.

The pipeline defines tumour-microenvironment niches on Visium data, tests how far their composition is conserved across cancer types and across spatially resolved platforms (Visium, CosMx, Xenium), and then asks whether a niche-derived transcriptional score adds prognostic information beyond standard clinico-pathological variables or predicts immune checkpoint blockade (ICB) response.

All input data are public. No new patient material was generated.

## Repository layout

```
src/pancancer_niche/     analysis library
  data/                  dataset registry, downloaders, spatial and bulk loaders
  analysis/              annotation, niche atlas, cross-cancer comparison,
                         niche conservation, ligand-receptor communication
  modeling/              signature construction, survival models, ICB response
  reporting/             figure generation
scripts/                 numbered pipeline steps (00 → 09)
configs/                 dataset and parameter configuration
tests/                   unit tests
models/                  fitted 21-gene niche score (LASSO-Cox coefficients)
results/tables/          numerical outputs underlying every reported statistic
requirements.txt         Python 3.8 environment
```

## Environment

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Heavy single-cell/spatial dependencies (scanpy, harmonypy, squidpy) are optional; when absent, the pipeline falls back to a PCA + numpy scoring path and says so in the log.

## Data sources

All accessions and file sizes are recorded in `configs/datasets.yaml` and `src/pancancer_niche/data/registry.py`.

| Role | Data | Accession |
|---|---|---|
| Reference single-cell atlas, 14 cancer types | 10x Genomics / GEO scRNA-seq compendia | listed in `configs/datasets.yaml` |
| Visium, BRCA / LUAD / COAD | spatial transcriptomics | GSE352711, 10x Visium breast, GSE346380 (CosMx LUAD), GSE348495 (CosMx CRC) |
| Xenium breast | 313-gene panel | 10x Xenium breast rep1 |
| Bulk expression and survival | TCGA pan-cancer, METABRIC | GDC, cBioPortal |
| ICB cohorts | four treated cohorts | GSE91061, GSE78220, GSE135222, GSE126044 |

Raw data are downloaded by `scripts/01_fetch_data.py`; nothing restricted is redistributed here.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 00 | `00_env_check.py` | environment and dependency report |
| 01 | `01_fetch_data.py` | raw downloads, integrity check |
| 02 | `02_pancancer_integrate.py` | integrated single-cell reference, 16 states |
| 03 | `03_unified_annotation.py` | per-spot state proportions, deconvolution QC |
| 04 | `04_niche_atlas.py` | 776 niches, 6 niche types, composition prototypes |
| 05 | `05_conservation_analysis.py` | cosine conservation, four null models, leave-one-cancer-out |
| 06 | `06_communication_compare.py` | ligand-receptor axis comparison |
| 07 | `07_tnbc_deepdive.py --exclude-sample 10x_xenium_breast_rep1_xenium_sample` | niche enrichment in 7 receptor-confirmed TNBC samples versus the other cancers; the Xenium breast sample without documented receptor status is excluded from the TNBC group |
| 08 | `08_survival_response.py` | 21-gene score, LASSO-Cox, incremental value, ICB response |
| 09 | `09_figures.py` | manuscript figures |
| 10 | `10_decision_curve.py` | decision-curve net benefit at 5 years (METABRIC) and for ICB response |
| 11 | `11_functional_variance.py` | share of functional-readout variance explained by niche type (within-sample, permutation test) |
| 12 | `12_conditional_value.py` | prespecified boundary conditions: incremental value within immune, proliferation, ECM, stage and grade strata |

Each step writes a run log and a JSON summary to `results/logs/`; the numbers in the manuscript are taken from `results/tables/`.

## Reproducibility notes

- Reference construction, null-model design and all thresholds are set in `configs/params.yaml`.
- Conservation calls use four null models (row-shuffled composition, randomised expression, block permutation, Dirichlet resampling); the criterion is a 95% confidence interval of the observed-minus-null effect that excludes zero in at least two cancer types.
- The 21-gene score coefficients are shipped in `models/niche_score_model.json`, so scores can be recomputed on any bulk matrix without refitting.
- Nested left-out-cancer validation, event-weighted stratified C-index and the permutation nulls are deterministic given the seeds in `configs/params.yaml`.

## Citation

If you use this code, please cite the article and the archived release:

```
Bai M, Sun J, Ni Z, Li Y. Conserved tumour microenvironment niches defined by Visium
replicate on CosMx and Xenium imaging platforms but yield limited incremental
prognostic value: a three-cancer cross-dataset comparison.
J Cancer Res Clin Oncol. 2026. doi:10.1007/s00432-XXX-XXXXX-X
```

Archived release: DOI assigned on Zenodo (see the badge added at publication).

## License

MIT. See `LICENSE`.

## Contact

Yanqi Li, The Fourth Hospital of China Medical University, Shenyang, China. yan_qi_li@126.com
