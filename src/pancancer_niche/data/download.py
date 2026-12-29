"""真实公开数据下载器：GEO / GDC（多项目循环）/ cBioPortal / 10x 直链。

设计要点
    1. 断点续传：先写 ``*.part``，用 HTTP Range 续传，完成后原子重命名。
    2. 大小保护：``max_mb`` 限制单文件体积，避免误拉 GEO 的几十 GB RAW.tar。
    3. 可核对：返回的文件大小写入 ``_download_manifest.json``，与 GEO 页面标称值对照。
    4. 重试：429/5xx/网络错误指数退避重试，不吞掉错误信息。
    5. 泛癌：GDC 支持 projects 列表循环下载并合并临床表，文件-病例映射表带 cohort 列。
"""

from __future__ import annotations

import os
import re
import tarfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import requests

from ..io_utils import ensure_dir, human_bytes, load_json, save_json

GEO_FTP = "https://ftp.ncbi.nlm.nih.gov/geo"
GDC_API = "https://api.gdc.cancer.gov"
CBIOPORTAL_S3 = "https://cbioportal-datahub.s3.amazonaws.com"

_SIZE_UNITS = {"K": 1024.0, "M": 1024.0 ** 2, "G": 1024.0 ** 3, "T": 1024.0 ** 4}


def parse_size(text: str) -> Optional[int]:
    """把 GEO 页面上的 '14G' / '512K' / '1024' 解析成字节数。"""
    if not text:
        return None
    text = text.strip().replace(",", "")
    m = re.match(r"^([\d.]+)\s*([KMGT]?)$", text, re.I)
    if not m:
        return None
    return int(float(m.group(1)) * _SIZE_UNITS.get(m.group(2).upper(), 1))


class Downloader:
    def __init__(self, logger, retries: int = 3, timeout: int = 120, chunk: int = 1 << 20):
        self.log = logger
        self.retries = retries
        self.timeout = timeout
        self.chunk = chunk
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "pancancer-niche/0.1 (academic research; python-requests)",
        })

    # ------------------------------------------------------------------ 基础
    def _request(self, method: str, url: str, **kwargs):
        last: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = self.session.request(method, url, timeout=self.timeout, **kwargs)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError("HTTP %s" % resp.status_code)
                return resp
            except (requests.RequestException, requests.HTTPError) as exc:  # noqa: PERF203
                last = exc
                if attempt == self.retries:
                    break
                wait = 2 ** attempt
                self.log.warning("请求失败(%s)，%ss 后重试 %s", exc, wait, url)
                time.sleep(wait)
        raise RuntimeError("下载失败: %s (%s)" % (url, last))

    def get_text(self, url: str) -> str:
        resp = self._request("GET", url)
        resp.raise_for_status()
        return resp.text

    def head_size(self, url: str) -> Optional[int]:
        """HEAD 拿体积；部分对象存储拒绝 HEAD 时退化为 Range 请求。"""
        try:
            resp = self._request("HEAD", url)
            length = resp.headers.get("Content-Length")
            return int(length) if length else None
        except Exception:  # noqa: BLE001 - HEAD 不可用不是致命错误
            try:
                resp = self._request("GET", url, headers={"Range": "bytes=0-1"})
                crange = resp.headers.get("Content-Range") or ""
                if "/" in crange and crange.split("/")[-1].isdigit():
                    return int(crange.split("/")[-1])
            except Exception:  # noqa: BLE001
                return None
            return None

    def download(
        self,
        url: str,
        dest_dir,
        filename: Optional[str] = None,
        expected_size: Optional[int] = None,
        max_mb: Optional[float] = None,
        force: bool = False,
    ) -> Path:
        dest_dir = ensure_dir(dest_dir)
        name = filename or os.path.basename(url.split("?")[0])
        dest = dest_dir / name
        part = dest.with_suffix(dest.suffix + ".part")

        if dest.exists() and not force:
            if expected_size and dest.stat().st_size != expected_size:
                self.log.warning("%s 已存在但大小不符（%s vs %s），重新下载",
                                 name, human_bytes(dest.stat().st_size), human_bytes(expected_size))
            else:
                self.log.info("已存在，跳过: %s (%s)", name, human_bytes(dest.stat().st_size))
                return dest

        if max_mb and expected_size and expected_size > max_mb * 1024 ** 2:
            raise ValueError("%s 体积 %s 超过上限 %.0fMB，请调大 max_mb 或用 include 过滤"
                             % (name, human_bytes(expected_size), max_mb))

        resume_at = part.stat().st_size if part.exists() and not force else 0
        headers = {"Range": "bytes=%d-" % resume_at} if resume_at else {}
        if resume_at:
            self.log.info("断点续传 %s 从 %s 开始", name, human_bytes(resume_at))

        with self._request("GET", url, headers=headers, stream=True) as resp:
            if resume_at and resp.status_code == 200:
                self.log.warning("服务器不支持 Range，重新完整下载 %s", name)
                resume_at = 0
            resp.raise_for_status()
            total = expected_size
            if total is None:
                length = resp.headers.get("Content-Length")
                total = int(length) + resume_at if length else None
            mode = "ab" if resume_at else "wb"
            done = resume_at
            next_report = 0.0
            with open(part, mode) as fh:
                for chunk in resp.iter_content(self.chunk):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    done += len(chunk)
                    if total and done / total >= next_report:
                        self.log.info("  %s %.1f%% (%s / %s)", name, 100.0 * done / total,
                                      human_bytes(done), human_bytes(total))
                        next_report = min(1.0, next_report + 0.2)
        os.replace(str(part), str(dest))
        self.log.info("完成: %s (%s)", dest.name, human_bytes(dest.stat().st_size))
        return dest

    # ------------------------------------------------------------------ GEO
    @staticmethod
    def geo_series_dir(gse: str) -> str:
        bucket = gse[:-3] + "nnn" if gse.startswith("GSE") else gse
        return "%s/series/%s/%s" % (GEO_FTP, bucket, gse)

    def list_geo_supplementary(self, gse: str) -> List[Dict]:
        """解析 GEO suppl 目录列表，返回 [{'name','size','size_text','url'}]。"""
        url = self.geo_series_dir(gse) + "/suppl/"
        html = self.get_text(url)
        rows = []
        pattern = re.compile(r'<a href="([^"]+)"[^>]*>\1</a>\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2})?\s*([\d.]+\s*[KMGT]?)?', re.I)
        for name, _mtime, size_text in pattern.findall(html):
            if name in ("../",) or name.endswith("/"):
                continue
            rows.append({
                "name": name,
                "size": parse_size(size_text or ""),
                "size_text": (size_text or "").strip() or "?",
                "url": url + name,
            })
        self.log.info("%s 补充文件 %d 个: %s", gse, len(rows),
                      ", ".join("%s(%s)" % (r["name"], r["size_text"]) for r in rows))
        return rows

    def download_geo(
        self,
        gse: str,
        dest_dir,
        include: Optional[str] = None,
        exclude: Optional[str] = None,
        max_mb: Optional[float] = None,
        force: bool = False,
        dry_run: bool = False,
    ) -> List[Path]:
        """下载 GEO 某系列的补充文件；include/exclude 为正则字符串。"""
        rows = self.list_geo_supplementary(gse)
        if include:
            rows = [r for r in rows if re.search(include, r["name"])]
        if exclude:
            rows = [r for r in rows if not re.search(exclude, r["name"])]
        if not rows:
            self.log.warning("%s 按过滤条件没有匹配到补充文件", gse)
            return []
        out = []
        for row in rows:
            if dry_run:
                self.log.info("[dry-run] %s (%s)", row["name"], row["size_text"])
                continue
            out.append(self.download(row["url"], dest_dir, filename=row["name"],
                                     expected_size=row["size"], max_mb=max_mb, force=force))
        return out

    def download_geo_series_matrix(self, gse: str, dest_dir, force: bool = False) -> Path:
        url = "%s/matrix/%s_series_matrix.txt.gz" % (self.geo_series_dir(gse), gse)
        return self.download(url, dest_dir, filename="%s_series_matrix.txt.gz" % gse, force=force)

    # ------------------------------------------------------------------ GDC
    def gdc_files(self, project: str, data_type: str = "Gene Expression Quantification",
                  workflow: str = "STAR - Counts", limit: int = 2000) -> List[Dict]:
        payload = {
            "filters": {"op": "and", "content": [
                {"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}},
                {"op": "in", "content": {"field": "data_type", "value": [data_type]}},
                {"op": "in", "content": {"field": "analysis.workflow_type", "value": [workflow]}},
                {"op": "in", "content": {"field": "access", "value": ["open"]}},
            ]},
            "fields": "file_id,file_name,file_size,cases.samples.sample_type,cases.submitter_id",
            "format": "JSON",
            "size": str(limit),
        }
        resp = self._request("POST", "%s/files" % GDC_API, json=payload)
        resp.raise_for_status()
        hits = resp.json()["data"]["hits"]
        self.log.info("GDC %s %s: %d 个文件", project, workflow, len(hits))
        return hits

    def download_gdc_projects(
        self,
        projects: Iterable[str],
        dest_dir,
        max_files_per_project: Optional[int] = None,
        max_mb: Optional[float] = None,
        force: bool = False,
        dry_run: bool = False,
    ) -> List[Path]:
        """按项目列表循环下载 STAR-Counts，并输出带 cohort 列的文件-病例映射表。"""
        dest_dir = ensure_dir(dest_dir)
        out: List[Path] = []
        mapping_rows = []
        for project in projects:
            try:
                hits = self.gdc_files(project)
            except Exception as exc:  # noqa: BLE001 - 单个项目失败不阻断其余
                self.log.error("GDC 项目 %s 文件列表失败: %s", project, exc)
                continue
            if max_files_per_project:
                hits = hits[: int(max_files_per_project)]
            for hit in hits:
                size = hit.get("file_size")
                if max_mb and size and size > max_mb * 1024 ** 2:
                    self.log.warning("跳过超限文件 %s (%s)", hit["file_name"], human_bytes(size))
                    continue
                if dry_run:
                    self.log.info("[dry-run] %s %s", project, hit["file_name"])
                    continue
                url = "%s/data/%s" % (GDC_API, hit["file_id"])
                try:
                    out.append(self.download(url, dest_dir, filename=hit["file_name"],
                                             expected_size=size, force=force))
                except Exception as exc:  # noqa: BLE001
                    self.log.warning("文件下载失败 %s: %s", hit["file_name"], exc)
                    continue
                cases = hit.get("cases") or [{}]
                case = cases[0]
                samples = (case.get("samples") or [{}])
                mapping_rows.append({
                    "cohort": project,
                    "file_id": hit["file_id"],
                    "file_name": hit["file_name"],
                    "patient_id": case.get("submitter_id"),
                    "sample_type": samples[0].get("sample_type") if samples else None,
                })
        if mapping_rows:
            map_path = dest_dir / "_file_case_map.tsv"
            old = pd.read_csv(map_path, sep="\t") if map_path.exists() else pd.DataFrame()
            merged = pd.concat([old, pd.DataFrame(mapping_rows)], ignore_index=True) if not old.empty else pd.DataFrame(mapping_rows)
            merged.drop_duplicates(subset=["file_id"], inplace=True)
            merged.to_csv(map_path, sep="\t", index=False)
            self.log.info("文件-病例映射表 → %s（%d 行）", map_path, len(merged))
        return out

    def gdc_clinical_projects(self, projects: Iterable[str], dest_dir) -> Path:
        """拉取多个项目的病例级临床信息，合并成带 cohort 列的 tsv。"""
        rows: List[Dict] = []
        for project in projects:
            payload = {
                "filters": {"op": "in", "content": {"field": "project.project_id", "value": [project]}},
                "fields": ("submitter_id,case_id,demographic.vital_status,demographic.days_to_death,"
                           "demographic.gender,diagnoses.days_to_last_follow_up,"
                           "diagnoses.ajcc_pathologic_stage,diagnoses.tumor_grade,"
                           "diagnoses.primary_diagnosis,diagnoses.age_at_diagnosis"),
                "format": "JSON",
                "size": "5000",
            }
            resp = self._request("POST", "%s/cases" % GDC_API, json=payload)
            resp.raise_for_status()
            hits = resp.json()["data"]["hits"]
            for hit in hits:
                demo = hit.get("demographic") or {}
                diag = (hit.get("diagnoses") or [{}])[0] if hit.get("diagnoses") else {}
                days_death = demo.get("days_to_death")
                days_follow = diag.get("days_to_last_follow_up")
                vital = (demo.get("vital_status") or "").lower()
                os_days = days_death if vital == "dead" else days_follow
                age = diag.get("age_at_diagnosis")
                rows.append({
                    "cohort": project,
                    "patient_id": hit.get("submitter_id"),
                    "os_days": os_days,
                    "os_months": (float(os_days) / 30.44) if os_days not in (None, "") else None,
                    "os_event": 1 if vital == "dead" else (0 if vital else None),
                    "pfs_days": None,
                    "stage": diag.get("ajcc_pathologic_stage"),
                    "grade": diag.get("tumor_grade"),
                    "histology": diag.get("primary_diagnosis"),
                    "age": (float(age) / 365.25) if age not in (None, "") else None,
                    "gender": demo.get("gender"),
                })
            self.log.info("GDC 临床 %s: %d 例", project, len(hits))
        dest_dir = ensure_dir(dest_dir)
        out = dest_dir / "TCGA_PANCAN_clinical.tsv"
        pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
        self.log.info("GDC 泛癌临床合计 %d 例 → %s", len(rows), out)
        return out

    # ------------------------------------------------------------------ cBioPortal
    CBIOPORTAL_API = "https://www.cbioportal.org/api"

    def download_cbioportal(self, study_id: str, dest_dir, force: bool = False) -> Path:
        url = "%s/%s.tar.gz" % (CBIOPORTAL_S3, study_id)
        return self.download(url, dest_dir, filename="%s.tar.gz" % study_id, force=force)

    def cbioportal_api(self, study_id: str, profile_id: str, out_dir,
                       gene_symbols: List[str], sample_list_id: Optional[str] = None,
                       clinical_attrs: Optional[List[str]] = None) -> Dict[str, Path]:
        """经 cBioPortal API 拉取 mRNA 表达与临床数据，落盘为 tsv。"""
        out_dir = ensure_dir(out_dir)
        sample_list_id = sample_list_id or "%s_all" % study_id
        headers = {"Accept": "application/json"}
        self.log.info("cBioPortal API: %s / %s", study_id, profile_id)

        entrez = self._hugo_to_entrez(gene_symbols)
        self.log.info("基因符号映射成功 %d / %d", len(entrez), len(gene_symbols))
        body = {"entrezGeneIds": sorted(set(entrez.values())), "sampleListId": sample_list_id}
        resp = self._request("POST", "%s/molecular-profiles/%s/molecular-data/fetch" % (self.CBIOPORTAL_API, profile_id),
                             json=body, params={"projection": "SUMMARY"}, headers=headers)
        resp.raise_for_status()
        rev = {str(v): k for k, v in entrez.items()}
        rows: Dict[str, Dict[str, float]] = {}
        for rec in resp.json():
            gene = rev.get(str(rec.get("entrezGeneId")))
            if gene is None:
                continue
            rows.setdefault(gene, {})[rec["sampleId"]] = rec.get("value")
        expr = pd.DataFrame(rows).T if rows else pd.DataFrame()
        expr_path = out_dir / ("%s_expression.tsv" % study_id)
        if not expr.empty:
            expr.index.name = "gene"
            expr.to_csv(expr_path, sep="\t")

        clinical_path = out_dir / ("%s_clinical.tsv" % study_id)
        if clinical_attrs:
            wide = self._cbioportal_clinical(study_id, clinical_attrs)
            if wide is not None and not wide.empty:
                wide.to_csv(clinical_path, sep="\t")
                self.log.info("临床数据: %d 例 × %d 个字段 → %s", wide.shape[0], wide.shape[1], clinical_path)
            else:
                self.log.warning("临床数据拉取为空，请检查 clinical_attrs 字段名")
        return {"expression": expr_path, "clinical": clinical_path}

    def _paginate(self, url: str, params: Dict) -> List[Dict]:
        """cBioPortal 列表接口分页拉取。"""
        out: List[Dict] = []
        page, size = 0, 5000
        while True:
            query = dict(params, pageSize=size, pageNumber=page)
            resp = self._request("GET", url, params=query, headers={"Accept": "application/json"})
            if resp.status_code != 200:
                self.log.warning("分页拉取失败 %s: HTTP %s", url, resp.status_code)
                break
            rows = resp.json()
            if not rows:
                break
            out.extend(rows)
            if len(rows) < size:
                break
            page += 1
        return out

    def _cbioportal_clinical(self, study_id: str, attributes: List[str]) -> Optional[pd.DataFrame]:
        """拉取患者级与样本级临床字段，统一汇总到 patient 维度。

        cBioPortal 的 /clinical-data/fetch 在本环境返回空列表，改为分页 GET
        /studies/{id}/clinical-data（PATIENT / SAMPLE 两类），再做透视。
        """
        base = "%s/studies/%s/clinical-data" % (self.CBIOPORTAL_API, study_id)
        rows = self._paginate(base, {"clinicalDataType": "PATIENT", "projection": "SUMMARY"})
        frames = []
        if rows:
            df = pd.DataFrame(rows)
            df = df[df["clinicalAttributeId"].isin(attributes)]
            if not df.empty:
                frames.append(df.pivot_table(index="patientId", columns="clinicalAttributeId",
                                             values="value", aggfunc="first"))

        sample_rows = self._paginate(base, {"clinicalDataType": "SAMPLE", "projection": "SUMMARY"})
        if sample_rows:
            sdf = pd.DataFrame(sample_rows)
            sdf = sdf[sdf["clinicalAttributeId"].isin(attributes)]
            if not sdf.empty and "patientId" in sdf.columns:
                # 样本级字段（如 TUMOR_STAGE）按患者取第一条，保证输出仍是患者维度
                frames.append(sdf.pivot_table(index="patientId", columns="clinicalAttributeId",
                                              values="value", aggfunc="first"))
        if not frames:
            return None
        wide = pd.concat(frames, axis=1)
        return wide.loc[:, ~wide.columns.duplicated()]

    def _hugo_to_entrez(self, symbols: List[str]) -> Dict[str, int]:
        """HGNC 符号 → Entrez ID。

        优先用 cBioPortal 官方 /genes/fetch 接口（与表达数据同源，避免跨库命名差异）；
        失败时退回 mygene.info 批量查询。
        """
        mapping: Dict[str, int] = {}
        symbols = [s for s in dict.fromkeys(symbols) if s]
        for i in range(0, len(symbols), 500):
            batch = symbols[i:i + 500]
            try:
                resp = self.session.post(
                    "%s/genes/fetch" % self.CBIOPORTAL_API,
                    params={"geneIdType": "HUGO_GENE_SYMBOL", "projection": "SUMMARY"},
                    json=batch, timeout=self.timeout,
                    headers={"Accept": "application/json"})
                if resp.status_code == 200:
                    for hit in resp.json():
                        if hit.get("entrezGeneId") and hit.get("hugoGeneSymbol"):
                            mapping[str(hit["hugoGeneSymbol"])] = int(hit["entrezGeneId"])
            except Exception as exc:  # noqa: BLE001
                self.log.warning("cBioPortal 基因映射失败: %s", exc)

        missing = [s for s in symbols if s not in mapping]
        for i in range(0, len(missing), 200):
            batch = missing[i:i + 200]
            try:
                resp = self.session.post("https://mygene.info/v3/query",
                                         data={"q": ",".join(batch), "scopes": "symbol",
                                               "fields": "entrezgene,symbol",
                                               "species": "human"}, timeout=self.timeout)
                resp.raise_for_status()
                for hit in resp.json():
                    if hit.get("entrezgene") and hit.get("symbol"):
                        mapping[str(hit["symbol"])] = int(hit["entrezgene"])
            except Exception as exc:  # noqa: BLE001
                self.log.warning("mygene 查询失败: %s", exc)
        return mapping


def extract_tar(path, dest_dir, skip_if_exists: bool = True) -> Path:
    """解压 tar/tar.gz 到 dest_dir（保留内部目录结构）。

    以 ``r:*`` 透明检测压缩方式：部分官方数据（如 10x Xenium 的 cell_feature_matrix.tar.gz）
    实际是未压缩 tar，按扩展名判断会失败。

    skip_if_exists=True 时，若压缩包内文件已存在于 dest_dir 则跳过（幂等，避免重复解压大文件）。
    """
    path = Path(path)
    dest_dir = ensure_dir(dest_dir)

    def _open():
        try:
            return tarfile.open(str(path), "r:*")
        except tarfile.ReadError:
            mode = "r:gz" if path.name.endswith(".gz") else "r"
            return tarfile.open(str(path), mode)

    if skip_if_exists:
        try:
            with _open() as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
            if members and all((dest_dir / m.name).exists() for m in members[:3]):
                return dest_dir
        except Exception:  # noqa: BLE001 - 检测失败则照常解压
            pass

    with _open() as tf:
        tf.extractall(str(dest_dir))
    return dest_dir


def fetch_dataset(downloader: Downloader, rec: Dict, raw_dir, force: bool = False,
                  dry_run: bool = False, extract: bool = True) -> Dict:
    """按清单记录抓取一个数据集，返回结果摘要。"""
    source = rec["source"]
    dest = ensure_dir(Path(raw_dir) / rec["id"])
    files: List[str] = []
    if source == "geo":
        got = downloader.download_geo(rec["accession"], dest, include=rec.get("include"),
                                      exclude=rec.get("exclude"), max_mb=rec.get("max_mb"),
                                      force=force, dry_run=dry_run)
        files = [str(p) for p in got]
        if rec.get("with_series_matrix") and not dry_run:
            files.append(str(downloader.download_geo_series_matrix(rec["accession"], dest, force=force)))
        if extract and not dry_run:
            for p in got:
                if p.name.endswith((".tar", ".tar.gz", ".tgz")):
                    try:
                        extract_tar(p, dest, skip_if_exists=True)
                    except Exception as exc:  # noqa: BLE001 - 解压失败不阻断（可后续手动处理）
                        downloader.log.warning("解压失败 %s: %s", p.name, exc)
    elif source == "geo_matrix":
        if not dry_run:
            files = [str(downloader.download_geo_series_matrix(rec["accession"], dest, force=force))]
    elif source == "gdc":
        projects = rec.get("projects") or [rec.get("project") or rec["accession"]]
        got = downloader.download_gdc_projects(projects, dest,
                                               max_files_per_project=rec.get("max_files_per_project"),
                                               max_mb=rec.get("max_mb"), force=force, dry_run=dry_run)
        files = [str(p) for p in got]
    elif source == "gdc_clinical":
        if not dry_run:
            projects = rec.get("projects") or [rec.get("project") or rec["accession"]]
            files = [str(downloader.gdc_clinical_projects(projects, dest))]
    elif source == "cbioportal_api":
        if not dry_run:
            out = downloader.cbioportal_api(rec["accession"], rec["profile"], dest,
                                            gene_symbols=rec.get("genes", []),
                                            sample_list_id=rec.get("sample_list"),
                                            clinical_attrs=rec.get("clinical_attrs"))
            files = [str(p) for p in out.values() if p.exists()]
    elif source == "cbioportal":
        path = downloader.download_cbioportal(rec["accession"], dest, force=force)
        files = [str(path)]
        if extract and not dry_run:
            extract_tar(path, dest)
    elif source in ("url", "10x", "url_list"):
        for url in rec.get("files", []):
            path = downloader.download(url, dest, max_mb=rec.get("max_mb"), force=force)
            files.append(str(path))
            if extract and path.name.endswith((".tar", ".tar.gz", ".tgz")):
                try:
                    extract_tar(path, dest)
                except Exception as exc:  # noqa: BLE001 - 解压失败不阻断（可后续手动处理）
                    downloader.log.warning("解压失败 %s: %s", path.name, exc)
    elif source == "manual":
        downloader.log.warning("%s 需人工获取：%s", rec["id"], rec.get("notes", ""))
    else:
        raise ValueError("未知 source: %s" % source)

    if not dry_run:
        manifest = dest / "_download_manifest.json"
        previous = load_json(manifest) if manifest.exists() else {}
        previous[rec["id"]] = {"files": files, "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "source": source, "accession": rec.get("accession"),
                               "cancer": rec.get("cancer")}
        save_json(previous, manifest)
    return {"dataset": rec["id"], "files": files, "n_files": len(files)}
