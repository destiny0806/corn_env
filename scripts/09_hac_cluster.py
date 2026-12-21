#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
09 HAC 聚类，召回需要交给 LLM 严格判断的归一化候选簇。

默认只聚类 entities / relations / locations，对应当前主流程需要人工/LLM 审核的三类。
如需处理全部 6 类，可加：--names all

输入：
    OUTPUT_ROOT/08_normalization_inputs/08_entities.txt 等

输出：
    OUTPUT_ROOT/09_hac_result/09_entities_clusters_for_llm.json
    OUTPUT_ROOT/09_hac_result/09_relations_clusters_for_llm.json
    OUTPUT_ROOT/09_hac_result/09_locations_clusters_for_llm.json
    OUTPUT_ROOT/09_hac_result/09_hac_all_report.json
    OUTPUT_ROOT/_logs/09_hac_cluster.log
"""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage as sch_linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kg_clean import config as cfg
from kg_clean.checkpoint import compute_fingerprint, is_up_to_date, save_checkpoint
from kg_clean.embedding import BGEEncoder
from kg_clean.normalization_rules import is_numeric_like
from kg_clean.extraction_profile import active_profile
from kg_clean.output_paths import HAC_RESULT_DIR, LOG_DIR, NORMALIZATION_INPUT_DIR


CATEGORY_FILES: Dict[str, str] = {
    "entities": "08_entities.txt",
    "relations": "08_relations.txt",
    "locations": "08_locations.txt",
    "times": "08_times.txt",
    "crops": "08_crops.txt",
    "diseases": "08_diseases.txt",
}

DEFAULT_NAMES = ["entities", "relations", "locations"]

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "entities": 0.20,
    "relations": 0.20,
    "locations": 0.25,
    "times": 0.15,
    "crops": 0.20,
    "diseases": 0.20,
}

# 说明：以上默认阈值是在 bge-m3 服务（KG_EMBED_BACKEND=service、无 instruction 前缀）
# 上用真实知识库词条扫描标定的（entities 3506 / relations 1607 / locations 227）。
# 参考：旧 bge-large-zh + instruction 时代的阈值是 entities 0.09 / relations 0.10 /
# locations 0.10；bge-m3 的距离尺度更小，沿用旧值会漏掉大量该合并的词。
# 若切回 KG_EMBED_BACKEND=local，请用 --thresholds 显式传回旧值。
THRESHOLD_CALIBRATED_BACKENDS = {"service:bge-m3"}

# 数值型词条的判定统一来自 kg_clean.normalization_rules（与 08、11 共用一份规则）。
# 默认不启用过滤：数值簇同样交给 10 步 LLM，结合三元组语境判断能否合并。

DEFAULT_LINKAGE = "complete"
MIN_CLUSTER_SIZE_FOR_LLM = 2
LARGE_CLUSTER_WARN_SIZE = 20
BATCH_SIZE = int(os.getenv("KG_HAC_BATCH_SIZE", "32"))


def get_output_root() -> Path:
    return Path(os.getenv("KG_OUTPUT_ROOT") or str(cfg.OUTPUT_ROOT)).expanduser().resolve()


def auto_model_path() -> Path:
    # TODO(bge-m3): 统一到 bge-m3 后，这里应改为 bge-m3（本地目录或 8001 服务）。
    return Path(os.getenv("KG_BGE_MODEL_PATH", "models/bge-large-zh")).expanduser().resolve()


def setup_logging(output_root: Path) -> None:
    log_dir = output_root / LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "09_hac_cluster.log"
    handlers: List[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def read_lines(path: Path) -> List[str]:
    if not path.exists():
        return []
    rows: List[str] = []
    seen = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = clean_item(line)
            if text and text not in seen:
                seen.add(text)
                rows.append(text)
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def write_text_lines(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    tmp.replace(path)


def clean_item(text: Any) -> str:
    text = str(text or "").strip().strip(" \t\r\n\"'`")
    if not text:
        return ""
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.replace("：", ":")
    text = text.replace("~", "～").replace("∼", "～")
    text = text.replace("^∘ C", "℃").replace("^∘C", "℃")
    text = text.replace("^\\circ C", "℃").replace("^\\circC", "℃")
    text = text.replace("°C", "℃").replace("℃ ", "℃")
    text = re.sub(r"(?<=\d)\s+℃", "℃", text)
    text = re.sub(r"(?<=\d)\s+(d|天|kg|g|mg|mL|ml|L|倍液|亩|hm2|hm²|%)", r"\1", text, flags=re.I)
    return text.strip()


def should_skip_item(text: str) -> bool:
    if not text:
        return True
    if len(text) == 1 and not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text):
        return True
    if re.fullmatch(r"[-_—~～,，.。;；:：/\\|()\[\]{}]+", text):
        return True
    return False


def embedding_text(text: str, mode: str, use_instruction: bool = True) -> str:
    """按当前 profile 给词条拼接 embedding instruction 前缀。

    前缀文案来自 kg_clean.extraction_profile（agri 与改造前逐字一致，public 为英文）。
    TODO(bge-m3): 后续统一到 bge-m3 时，这里要连同 auto_model_path() 一起换成
      bge-m3 服务/模型，并按 bge-m3 的 instruction 约定复核前缀。
    """
    if not use_instruction:
        return text
    prefixes = active_profile().hac_instruction_prefixes
    prefix = prefixes.get(mode) or prefixes.get("entities") or ""
    return f"{prefix}{text}"


def build_encoder(model_path: Path, verbose: bool = True) -> BGEEncoder:
    """构建与离线建库/在线检索完全一致的 embedding 编码器。

    - ``KG_EMBED_BACKEND=service``（默认）：调用 bge-m3 服务，忽略 ``model_path``。
    - ``KG_EMBED_BACKEND=local``：沿用本地 transformers 模型（改造前行为）。
    """
    backend = (cfg.EMBED_BACKEND or "service").strip().lower()
    if backend == "service":
        logging.info("embedding 后端：bge-m3 服务 %s (model=%s)", cfg.EMBED_SERVICE_URL, cfg.EMBED_SERVICE_MODEL)
        return BGEEncoder(verbose=verbose, backend="service")
    if not model_path.exists():
        raise FileNotFoundError(
            f"BGE 模型目录不存在：{model_path}\n"
            "请设置：export KG_BGE_MODEL_PATH=./models/bge-large-zh"
        )
    logging.info("embedding 后端：本地模型 %s", model_path)
    return BGEEncoder(model_path=model_path, verbose=verbose, backend="local")


# ---------------------------------------------------------------------------
# HAC 内存说明（2026-10-09）
#
# 两次 OOM 的教训：
#   1) squareform(pdist(...)) 会额外生成 n×n 方阵，而 sklearn 在
#      metric="precomputed" 时内部又会把方阵压回 condensed 向量 —— 方阵纯属冗余。
#   2) scipy 的 nn_chain（complete/average/weighted/ward 走这里）会再复制一份
#      condensed 距离数组（实测：n=8000 时 linkage 峰值恰好再涨 0.238 GiB）。
#   n=48402 时 condensed 本身 8.73 GiB，复制后 17.5 GiB > 容器 16 GiB 上限。
#
# 因此大输入改用「候选边 -> 连通分量 -> 分量内精确切树」：
#   - 分块矩阵乘法找出所有余弦距离 <= t+margin 的点对（内存 O(block×n)）；
#   - 用连通分量把点集切成互不相干的子问题（每块通常很小）；
#   - 每块内部仍用 pdist + scipy linkage + fcluster 精确切树。
#
# 为什么等价（complete / single linkage）：
#   在阈值 t 处形成的任一簇，complete linkage 要求簇内任意两点距离 <= t，
#   single linkage 要求簇内由 <= t 的边连通 —— 两种情况簇都必然落在同一个
#   连通分量里；而跨分量的合并高度一定 > t，不会出现在 t 处的解里。
#   多带进来的边只会让分量变大，最终按 t 切树的结果不变。
#   average linkage 不满足该性质（均值 <= t 不要求逐对 <= t），故大输入时拒绝。
# ---------------------------------------------------------------------------
HAC_DECOMPOSITION_MIN_N = int(os.getenv("KG_HAC_DECOMP_MIN_N", "12000"))
HAC_EDGE_MARGIN = float(os.getenv("KG_HAC_EDGE_MARGIN", "0.002"))
HAC_BLOCK_BYTES = int(os.getenv("KG_HAC_BLOCK_BYTES", str(2 * 10 ** 8)))


def _linkage_cut_full(vectors: np.ndarray, threshold: float, linkage: str) -> np.ndarray:
    """原始路径：n×n 距离方阵 + sklearn。仅用于小规模输入（保证与历史结果一致）。"""
    distance_matrix = squareform(pdist(vectors, metric="cosine"))
    try:
        clustering = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage=linkage, distance_threshold=threshold)
    except TypeError:
        clustering = AgglomerativeClustering(n_clusters=None, affinity="precomputed", linkage=linkage, distance_threshold=threshold)
    return np.asarray(clustering.fit_predict(distance_matrix), dtype=np.int64)


def _candidate_edges(vectors: np.ndarray, threshold: float):
    """分块矩阵乘法，返回所有余弦距离 <= threshold + margin 的点对 (i<j)。"""
    X = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, np.float32(1e-12))
    X = X / norms
    n = X.shape[0]
    limit = np.float32(threshold + HAC_EDGE_MARGIN)
    block = max(1, min(n, int(HAC_BLOCK_BYTES / max(1, 4 * n))))
    rows, cols = [], []
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        dist = np.float32(1.0) - (X[i0:i1] @ X.T)
        bi, bj = np.nonzero(dist <= limit)
        gi = bi.astype(np.int64) + i0
        gj = bj.astype(np.int64)
        keep = gj > gi
        if keep.any():
            rows.append(gi[keep])
            cols.append(gj[keep])
        del dist, bi, bj, gi, gj, keep
    if not rows:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(rows), np.concatenate(cols)


def _linkage_cut_decomposed(vectors: np.ndarray, threshold: float, linkage: str) -> np.ndarray:
    n = vectors.shape[0]
    rows, cols = _candidate_edges(vectors, threshold)
    if rows.size:
        logging.info("候选边（距离<=%.4f）：%d 条", threshold + HAC_EDGE_MARGIN, rows.size)
        graph = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
        n_comp, comp = connected_components(graph, directed=False)
    else:
        n_comp, comp = n, np.arange(n, dtype=np.int64)
    logging.info("连通分量：%d 个（最大分量 %d）", n_comp, int(np.bincount(comp).max()))
    del rows, cols

    labels = np.empty(n, dtype=np.int64)
    order = np.argsort(comp, kind="stable")
    boundaries = np.nonzero(np.diff(comp[order]))[0] + 1
    groups = np.split(order, boundaries)
    del comp, order, boundaries

    next_label = 0
    largest = 0
    for members in groups:
        size = members.size
        if size == 1:
            labels[members[0]] = next_label
            next_label += 1
            continue
        largest = max(largest, size)
        condensed = pdist(vectors[members], metric="cosine")
        tree = sch_linkage(condensed, method=linkage)
        sub = fcluster(tree, t=threshold, criterion="distance").astype(np.int64)
        uniq, inv = np.unique(sub, return_inverse=True)
        labels[members] = inv.reshape(-1) + next_label
        next_label += int(uniq.size)
        del condensed, tree, sub
    logging.info("分量内切树完成：最大参与分量 %d，产出簇数 %d", largest, next_label)
    return labels


def run_hac(vectors: np.ndarray, threshold: float, linkage: str = DEFAULT_LINKAGE) -> np.ndarray:
    n = vectors.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([0], dtype=int)
    if n < HAC_DECOMPOSITION_MIN_N:
        return _linkage_cut_full(vectors, threshold, linkage)
    if linkage == "average":
        raise RuntimeError(
            f"average linkage 在 n>={HAC_DECOMPOSITION_MIN_N} 时无法用连通分量分解精确求解"
            "（均值距离<=t 不要求逐对<=t）。请改用 --linkage complete，或调小输入规模。"
        )
    return _linkage_cut_decomposed(vectors, threshold, linkage)


def build_clusters(items: List[str], labels: np.ndarray) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[str]] = {}
    for item, label in zip(items, labels):
        grouped.setdefault(int(label), []).append(item)

    clusters: List[Dict[str, Any]] = []
    idx = 1
    for _, members in sorted(grouped.items(), key=lambda x: (-len(x[1]), x[0])):
        members = sorted(members)
        if len(members) < MIN_CLUSTER_SIZE_FOR_LLM:
            continue
        clusters.append({
            "cluster_id": f"cluster_{idx:04d}",
            "size": len(members),
            "items": members,
            "large_cluster_warning": len(members) >= LARGE_CLUSTER_WARN_SIZE,
        })
        idx += 1
    return clusters


def process_one_category(name: str, input_path: Path, output_dir: Path, encoder: BGEEncoder, threshold: float, linkage: str, use_instruction: bool, numeric_filter: bool = False) -> Dict[str, Any]:
    logging.info("=" * 80)
    logging.info("处理类别：%s", name)
    raw_items = read_lines(input_path)
    items = [x for x in raw_items if not should_skip_item(x)]

    excluded_numeric: List[str] = []
    if numeric_filter:
        kept: List[str] = []
        for item in items:
            if is_numeric_like(item):
                excluded_numeric.append(item)
            else:
                kept.append(item)
        items = kept
        if excluded_numeric:
            write_text_lines(output_dir / f"09_{name}_numeric_excluded.txt", excluded_numeric)
            logging.info("数值型词条过滤：%d 个（原 %d -> 保留 %d）", len(excluded_numeric), len(raw_items), len(items))

    report: Dict[str, Any] = {
        "name": name,
        "input_file": str(input_path),
        "threshold": threshold,
        "linkage": linkage,
        "embedding_backend": cfg.EMBED_BACKEND,
        "embedding_model": cfg.EMBED_SERVICE_MODEL if cfg.EMBED_BACKEND == "service" else cfg.BGE_MODEL_PATH,
        "instruction_enabled": bool(use_instruction),
        "numeric_filter_enabled": bool(numeric_filter),
        "numeric_excluded": len(excluded_numeric),
        "raw_items": len(raw_items),
        "valid_items": len(items),
        "clusters_for_llm": 0,
        "clustered_items_for_llm": 0,
        "status": "ok",
    }

    if not items:
        clusters: List[Dict[str, Any]] = []
        report["status"] = "empty"
    elif len(items) == 1:
        clusters = []
        report["status"] = "single_item"
    else:
        emb_inputs = [embedding_text(x, name, use_instruction=use_instruction) for x in items]
        vectors = encoder.encode_texts(emb_inputs, batch_size=BATCH_SIZE, show_progress=True)
        labels = run_hac(vectors, threshold=threshold, linkage=linkage)
        clusters = build_clusters(items, labels)
        report["clusters_for_llm"] = len(clusters)
        report["clustered_items_for_llm"] = sum(c["size"] for c in clusters)
        report["label_count"] = len(set(map(int, labels)))
        report["label_size_distribution"] = dict(Counter(map(int, labels)))

    output = {
        "schema_version": "hac_clusters_for_llm_v2",
        "method": "bge_embedding_agglomerative_clustering",
        "name": name,
        "threshold": threshold,
        "linkage": linkage,
        "input_file": str(input_path),
        "clusters": clusters,
    }
    json_path = output_dir / f"09_{name}_clusters_for_llm.json"
    write_json(json_path, output)
    logging.info("输出：%s clusters=%d", json_path, len(clusters))
    return report


def parse_names(value: str) -> List[str]:
    value = (value or "default").strip().lower()
    if value in {"", "default"}:
        return list(DEFAULT_NAMES)
    if value == "all":
        return list(CATEGORY_FILES.keys())
    names = [x.strip() for x in value.split(",") if x.strip()]
    bad = [x for x in names if x not in CATEGORY_FILES]
    if bad:
        raise ValueError(f"未知类别：{bad}，可选：{list(CATEGORY_FILES.keys())}")
    return names


def parse_thresholds(value: str) -> Dict[str, float]:
    result = dict(DEFAULT_THRESHOLDS)
    if not value:
        return result
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"阈值格式错误：{part}，应为 name=0.15")
        name, threshold = part.split("=", 1)
        name = name.strip()
        if name not in CATEGORY_FILES:
            raise ValueError(f"未知类别：{name}")
        result[name] = float(threshold.strip())
    return result


def main() -> None:
    output_root = get_output_root()
    parser = argparse.ArgumentParser(description="09 HAC clustering with BGE + AgglomerativeClustering.")
    parser.add_argument("--output-root", default=str(output_root), help="新流程输出根目录，默认读取 KG_OUTPUT_ROOT。")
    parser.add_argument("--input-dir", default="", help="08_prepare_normalization_inputs.py 输出目录。")
    parser.add_argument("--output-dir", default="", help="09 HAC 输出目录。")
    parser.add_argument("--model-path", default="", help="本地 BGE 模型目录。")
    parser.add_argument("--names", default="all", help="default/entities,relations,locations/all 或逗号分隔类别")
    parser.add_argument("--thresholds", default="", help="覆盖阈值，例如：entities=0.14,relations=0.20")
    parser.add_argument("--linkage", default=DEFAULT_LINKAGE, choices=["complete", "average", "single"], help="HAC linkage。")
    parser.add_argument(
        "--use-instruction",
        action="store_true",
        help="给 embedding 输入拼接 profile instruction 前缀（默认不加；bge-m3 官方用法无需前缀，bge-large-zh 时代默认加）。",
    )
    parser.add_argument(
        "--numeric-filter",
        action="store_true",
        help="启用 entities 的数值型词条过滤（默认关闭：数值簇交给 10 步 LLM 结合三元组语境判断）。",
    )
    parser.add_argument("--force", action="store_true", help="忽略断点，强制重算")
    args = parser.parse_args()

    output_root = Path(args.output_root).expanduser().resolve()
    setup_logging(output_root)
    input_dir = Path(args.input_dir).expanduser().resolve() if args.input_dir else output_root / NORMALIZATION_INPUT_DIR
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else output_root / HAC_RESULT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model_path).expanduser().resolve() if args.model_path else auto_model_path()
    names = parse_names(args.names)
    thresholds = parse_thresholds(args.thresholds)

    # ---- 断点：输入与聚类参数一致、输出完整时直接跳过 ----
    param_sig = "|".join([
        ",".join(names),
        f"linkage={args.linkage}",
        f"inst={int(args.use_instruction)}",
        f"num={int(args.numeric_filter)}",
        f"backend={cfg.EMBED_BACKEND}",
        f"thr={json.dumps({k: thresholds[k] for k in names}, sort_keys=True)}",
    ])
    ckpt_name = "09_hac_cluster__" + hashlib.sha1(param_sig.encode("utf-8")).hexdigest()[:10]
    input_paths = [input_dir / CATEGORY_FILES[name] for name in names]
    output_paths = [output_dir / f"09_{name}_clusters_for_llm.json" for name in names] + [
        output_dir / "09_hac_all_report.json"
    ]
    fingerprint = compute_fingerprint(input_paths)
    if not args.force and is_up_to_date(
        output_root, ckpt_name, fingerprint=fingerprint, outputs=output_paths
    ):
        logging.info("[SKIP] 09 输入与聚类参数未变化且输出完整，跳过（--force 可强制重算）")
        return

    logging.info("输出根目录：%s", output_root)
    logging.info("HAC 输入目录：%s", input_dir)
    logging.info("HAC 输出目录：%s", output_dir)
    logging.info("embedding 后端：%s", cfg.EMBED_BACKEND)
    logging.info("本地 BGE 模型目录（service 后端忽略）：%s", model_path)
    logging.info("处理类别：%s", names)

    if not input_dir.exists():
        raise FileNotFoundError(f"HAC 输入目录不存在：{input_dir}\n请先运行：python scripts/08_prepare_normalization_inputs.py")

    all_reports: Dict[str, Any] = {
        "schema_version": "hac_all_report_v2",
        "method": "bge_embedding_agglomerative_clustering",
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "model_path": str(model_path),
        "embedding_backend": cfg.EMBED_BACKEND,
        "embedding_model": cfg.EMBED_SERVICE_MODEL if cfg.EMBED_BACKEND == "service" else str(model_path),
        "instruction_enabled": bool(args.use_instruction),
        "threshold_calibrated_for_backend": cfg.EMBED_BACKEND == "local",
        "default_names": DEFAULT_NAMES,
        "reports": {},
    }

    existing_nonempty = []
    for name in names:
        input_path = input_dir / CATEGORY_FILES[name]
        if input_path.exists() and read_lines(input_path):
            existing_nonempty.append(name)

    if not existing_nonempty:
        logging.warning("所有待聚类输入均为空；写出空聚类结果，不加载 BGE 模型。")
        for name in names:
            input_path = input_dir / CATEGORY_FILES[name]
            clusters_output = {
                "schema_version": "hac_clusters_for_llm_v2",
                "method": "bge_embedding_agglomerative_clustering",
                "name": name,
                "threshold": thresholds[name],
                "linkage": args.linkage,
                "input_file": str(input_path),
                "clusters": [],
            }
            write_json(output_dir / f"09_{name}_clusters_for_llm.json", clusters_output)
            all_reports["reports"][name] = {
                "name": name,
                "input_file": str(input_path),
                "threshold": thresholds[name],
                "linkage": args.linkage,
                "numeric_filter_enabled": args.numeric_filter and name == "entities",
                "numeric_excluded": 0,
                "raw_items": 0,
                "valid_items": 0,
                "clusters_for_llm": 0,
                "clustered_items_for_llm": 0,
                "status": "empty",
            }
            write_json(output_dir / "09_hac_all_report.json", all_reports)
            logging.info("09 HAC 完成，总报告：%s", output_dir / "09_hac_all_report.json")
            save_checkpoint(
                output_root,
                ckpt_name,
                fingerprint=fingerprint,
                outputs=output_paths,
                extra={"names": names, "status": "empty"},
            )
            return

    encoder = build_encoder(model_path)

    for name in names:
        input_path = input_dir / CATEGORY_FILES[name]
        if not input_path.exists():
            logging.warning("输入文件不存在，跳过：%s", input_path)
            all_reports["reports"][name] = {"name": name, "input_file": str(input_path), "status": "missing"}
            continue
        all_reports["reports"][name] = process_one_category(
            name=name,
            input_path=input_path,
            output_dir=output_dir,
            encoder=encoder,
            threshold=thresholds[name],
            linkage=args.linkage,
            use_instruction=args.use_instruction,
            numeric_filter=args.numeric_filter and name == "entities",
        )

    write_json(output_dir / "09_hac_all_report.json", all_reports)
    logging.info("09 HAC 完成，总报告：%s", output_dir / "09_hac_all_report.json")
    save_checkpoint(
        output_root,
        ckpt_name,
        fingerprint=fingerprint,
        outputs=output_paths,
        extra={"names": names},
    )


if __name__ == "__main__":
    main()
