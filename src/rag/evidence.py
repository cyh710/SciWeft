"""证据选择：从检索命中里组装给 LLM 的证据窗口（W1 收尾，按诊断结果设计）。

诊断（experiments/baseline-bm25_dev_1026_0018）发现三个缺陷：
1. top-N chunk 常被同一篇文档占满 -> 跨文档题召不全（gold=2篇 时召回率仅 40%）；
2. 文档对但块不对 -> BM25 按词重叠排序，含答案的块可能排在更后；
3. 因此模型大量"证据不足"过度拒答（17/49）。

证据窗口策略：
- top_chunks : 直接取 top-N chunk（基线）
- top_chunks_dedup: 保留 top-N 主块，对邻接上下文去重，用省下的词数补入其他文档
- doc_diverse: 取前 D 篇不同文档，每篇取其最佳 1 块（文档级去重）
- doc_grouped: 取前 D 篇文档，每篇取其最佳 C 块（文档去重 + 深度覆盖）
三者都可叠加 keep_neighbor：附带所选块前后相邻块，缓解跨块断裂。
"""
from __future__ import annotations

from src.schemas import Chunk, Hit

_EvidencePart = tuple[tuple[str, str], str]


def _chunk_seq(chunk_id: str) -> int:
    try:
        return int(chunk_id.rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return 0


def _window(text: str, from_end: bool, n_words: int) -> str:
    words = text.split()
    return " ".join(words[-n_words:] if from_end else words[:n_words])


def _evidence_parts(hit: Hit, chunks: dict[str, Chunk], keep_neighbors: bool,
                    neighbor_words: int) -> list[_EvidencePart]:
    chunk = chunks.get(hit.chunk_id)
    parts = [((hit.chunk_id, "full"), chunk.text if chunk is not None else hit.snippet)]
    if chunk is None or not keep_neighbors:
        return parts

    seq = _chunk_seq(chunk.chunk_id)
    for offset, side, label in ((-1, "tail", "[...preceding context...] "),
                                (1, "head", "[...following context...] ")):
        neighbor = chunks.get(f"{chunk.ref_id}:{seq + offset}")
        if neighbor is None:
            continue
        if neighbor_words > 0:
            part = ((neighbor.chunk_id, side), label + _window(neighbor.text, offset < 0, neighbor_words))
        else:
            part = ((neighbor.chunk_id, "full"), label + neighbor.text)
        if offset < 0:
            parts.insert(0, part)
        else:
            parts.append(part)
    return parts


def _deduplicate_windows(windows: list[tuple[Hit, list[_EvidencePart]]], candidates: list[Hit],
                         chunks: dict[str, Chunk], max_total_words: int | None) -> list[tuple[Hit, str]]:
    # 主块全部保留原始排名。邻块已经作为主块展示时，无需再展示其全文或首尾片段。
    anchors = {hit.chunk_id for hit, _ in windows}
    seen_parts: set[tuple[str, str]] = set()
    seen_refs = {hit.ref_id for hit, _ in windows}
    compacted = []
    original_words = 0
    compacted_words = 0
    for hit, parts in windows:
        kept = []
        for key, text in parts:
            words = len(text.split())
            original_words += words
            chunk_id, _ = key
            if chunk_id == hit.chunk_id or (chunk_id not in anchors and key not in seen_parts):
                kept.append(text)
                seen_parts.add(key)
                compacted_words += words
        compacted.append((hit, "\n".join(kept)))

    budget = original_words if max_total_words is None else min(original_words, max_total_words)
    remaining = budget - compacted_words
    for hit in candidates:
        if remaining <= 0:
            break
        if hit.ref_id in seen_refs:
            continue
        chunk = chunks.get(hit.chunk_id)
        text = chunk.text if chunk is not None else hit.snippet
        words = len(text.split())
        if 0 < words <= remaining:
            compacted.append((hit, text))
            seen_refs.add(hit.ref_id)
            remaining -= words
    return compacted


def select_evidence(hits: list[Hit], chunks_by_id: dict[str, Chunk], strategy: str = "doc_grouped",
                    n_evidence: int = 6, n_docs: int = 4, per_doc: int = 2,
                    keep_neighbors: bool = True, neighbor_words: int = 0,
                    max_total_words: int | None = None) -> tuple[list[Hit], dict[str, str]]:
    """返回 (送给 LLM 的 hit 列表, chunk_id -> 文本 映射)。

    keep_neighbors=True 时附带相邻块内容：
    - neighbor_words=0 -> 拼接相邻块的完整内容（准确率最高，证据体积 3 倍）；
    - neighbor_words>0 -> 只取相邻块首尾各 N 词的窗口（体积约为整块的 1/2）。
    实测（dev 代理指标"答案值出现在证据中"）：无邻接 79.6% / 窗口200词 79.6% /
    整块 83.7%。本项目的瓶颈是准确率不是 token 成本，故默认取整块。

    top_chunks_dedup 对同一块的完整文本或同方向邻接片段去重，在 top_chunks 的
    正文词数内，依重排顺序为每个未覆盖文档至多补入一个完整主块。

    max_total_words（默认 None = 不设预算，行为与历史一致）：证据总词数上限，
    按 rank 顺序累加；下一块装不下时截断到剩余额度（加 "[...truncated...]" 标记）
    并停止，其后命中整体丢弃。返回的 hit 列表与文本映射同步裁剪——被预算丢掉
    的块不在窗口内，引用契约（引用仅限证据窗口）由 generate 层据 hit 列表保证。
    非 None 但 <=0 视为配置笔误，直接 ValueError（静默产出空证据会让全题拒答）。
    """
    if max_total_words is not None and max_total_words <= 0:
        raise ValueError(f"max_total_words 必须为正整数或 None，得到 {max_total_words!r}")
    if not hits:
        return [], {}

    if strategy == "ranked_passages":
        # LexicalReranker supplies verbatim passages in rank order. Repeated windows
        # in overlapping chunks of the same paper should only use one evidence slot.
        kept_passages = []
        passage_texts = {}
        seen = set()
        remaining = max_total_words
        for hit in hits:
            if len(kept_passages) >= n_evidence or remaining == 0:
                break
            text = hit.snippet.strip()
            key = (hit.ref_id, text)
            if not text or key in seen or hit.chunk_id in passage_texts:
                continue
            seen.add(key)
            if remaining is not None:
                words = text.split()
                if len(words) > remaining:
                    text = " ".join(words[:remaining])
                remaining -= min(remaining, len(words))
            kept_passages.append(hit)
            passage_texts[hit.chunk_id] = text
        return kept_passages, passage_texts

    if strategy in ("top_chunks", "top_chunks_dedup"):
        chosen = hits[:n_evidence]
    else:
        best_per_doc: dict[str, Hit] = {}
        for h in hits:
            if h.ref_id not in best_per_doc:
                best_per_doc[h.ref_id] = h
        order = sorted(best_per_doc.values(), key=lambda h: h.rank)
        picked: list[Hit] = []
        if strategy == "doc_diverse":
            for h in order[:n_docs]:
                picked.append(h)
        else:  # doc_grouped
            by_doc: dict[str, list[Hit]] = {}
            for h in hits:
                by_doc.setdefault(h.ref_id, []).append(h)
            for h in order[:n_docs]:
                picked.extend(by_doc[h.ref_id][:per_doc])
        picked = picked[:n_evidence]
        chosen = picked

    windows = [(h, _evidence_parts(h, chunks_by_id, keep_neighbors, neighbor_words)) for h in chosen]
    deduplicate = strategy == "top_chunks_dedup"
    if deduplicate:
        rendered = _deduplicate_windows(windows, hits[n_evidence:], chunks_by_id, max_total_words)
    else:
        rendered = [(h, "\n".join(text for _, text in parts)) for h, parts in windows]

    texts: dict[str, str] = {}
    kept: list[Hit] = []
    used = 0
    for h, full in rendered:
        if max_total_words is not None:
            words = full.split()
            remaining = max_total_words - used
            if remaining <= 0:
                break
            if len(words) > remaining:
                if deduplicate:
                    # 截断时优先保留主块，避免剩余额度全部落在前置邻块或标记上。
                    chunk = chunks_by_id.get(h.chunk_id)
                    core_words = (chunk.text if chunk is not None else h.snippet).split()
                    if len(core_words) >= remaining:
                        words = core_words
                    if remaining > 1:
                        full = " ".join(words[:remaining - 1] + ["[...truncated...]"])
                    else:
                        full = words[0]
                else:
                    full = " ".join(words[:remaining]) + " [...truncated...]"
        texts[h.chunk_id] = full
        kept.append(h)
        if max_total_words is not None:
            used += len(full.split())
    return kept, texts
