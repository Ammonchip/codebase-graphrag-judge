import json
import math
import re
from collections import Counter, deque
from pathlib import Path
from typing import Literal

import networkx as nx
from pydantic import BaseModel, Field

from step1_ast_graph_builder import (
    ARTIFACTS_DIR,
    AstCodeGraphBuilder,
    write_sample_codebase,
)

SEMANTIC_TRAVERSAL_RELATIONS = {"CALLS", "INHERITS", "DEFINES_METHOD"}


class RetrievedCodeChunk(BaseModel):
    node_id: str
    kind: Literal["module", "class", "function", "method"]
    qualified_name: str
    citation: str = Field(description="Referencia exata arquivo:linha_inicial-linha_final")
    hop: int = Field(ge=0)
    relation_path: str = Field(description="Caminho de dependencias desde a semente ate este no.")
    rrf_score: float
    signature: str
    docstring: str
    source_code: str


class GraphRetrievalResult(BaseModel):
    query: str
    seed_nodes: list[str]
    total_chunks: int
    max_hops: int
    chunks: list[RetrievedCodeChunk]

    def format_for_llm(self) -> str:
        """Serializa os trechos recuperados com metadados de grafo e citacoes."""
        sections: list[str] = []
        for idx, chunk in enumerate(self.chunks, start=1):
            header = (
                f"### Contexto #{idx} | {chunk.node_id} [{chunk.citation}]\n"
                f"- Tipo: `{chunk.kind}` | Hop: `{chunk.hop}` | Caminho: `{chunk.relation_path}`\n"
                f"- Assinatura: `{chunk.signature}`"
            )
            sections.append(f"{header}\n```python\n{chunk.source_code}\n```")
        return "\n\n".join(sections)


def tokenize_code(text: str) -> list[str]:
    """Divide texto e identificadores snake_case / CamelCase em tokens normalizados."""
    raw_parts = re.findall(r"[A-Za-z0-9]+", text)
    tokens: list[str] = []
    for part in raw_parts:
        camel_splits = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part).split()
        for sub in camel_splits:
            lowered = sub.lower()
            if len(lowered) >= 2:
                tokens.append(lowered)
    return tokens


class HybridGraphRetriever:
    """Combina BM25 + Exact Symbol Match via RRF e expande vizinhanca multi-hop no NetworkX."""

    def __init__(self, graph: nx.DiGraph, k1: float = 1.5, b: float = 0.75) -> None:
        self.graph = graph
        self.k1 = k1
        self.b = b

        self.candidate_ids: list[str] = [
            nid
            for nid, attrs in graph.nodes(data=True)
            if attrs.get("kind") in {"class", "function", "method"}
        ]
        self.doc_tokens: dict[str, list[str]] = {}
        self.doc_tf: dict[str, Counter[str]] = {}
        self.df: Counter[str] = Counter()

        for nid in self.candidate_ids:
            attrs = graph.nodes[nid]
            weighted_corpus = (
                f"{attrs['name']} {attrs['name']} "
                f"{attrs['qualified_name']} "
                f"{attrs['signature']} "
                f"{attrs.get('docstring', '')} "
                f"{attrs['source_code']}"
            )
            toks = tokenize_code(weighted_corpus)
            self.doc_tokens[nid] = toks
            tf = Counter(toks)
            self.doc_tf[nid] = tf
            for term in tf:
                self.df[term] += 1

        total_len = sum(len(t) for t in self.doc_tokens.values())
        self.avgdl = (total_len / len(self.candidate_ids)) if self.candidate_ids else 1.0

    def _bm25_scores(self, query_tokens: list[str]) -> dict[str, float]:
        n_docs = len(self.candidate_ids)
        scores: dict[str, float] = {}
        for nid in self.candidate_ids:
            tf = self.doc_tf[nid]
            dl = len(self.doc_tokens[nid])
            score = 0.0
            for q_tok in query_tokens:
                freq = tf.get(q_tok, 0)
                if freq == 0:
                    continue
                df = self.df.get(q_tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            scores[nid] = score
        return scores

    def _symbol_match_scores(self, query: str, query_tokens: list[str]) -> dict[str, float]:
        query_lower = query.lower()
        q_set = set(query_tokens)
        scores: dict[str, float] = {}
        for nid in self.candidate_ids:
            attrs = self.graph.nodes[nid]
            sym_name = attrs["name"].lower()
            qual_name = attrs["qualified_name"].lower()
            score = 0.0
            if sym_name in query_lower:
                score += 10.0
            if qual_name in query_lower:
                score += 12.0
            name_tokens = set(tokenize_code(attrs["name"]))
            overlap = len(q_set & name_tokens)
            if overlap > 0:
                score += overlap * 2.5
            scores[nid] = score
        return scores

    def _rank_seeds_rrf(
        self,
        query: str,
        top_k: int = 2,
        rrf_k: int = 60,
    ) -> list[tuple[str, float]]:
        q_tokens = tokenize_code(query)
        if not q_tokens:
            return []

        bm25 = self._bm25_scores(q_tokens)
        sym = self._symbol_match_scores(query, q_tokens)

        bm25_ranked = [
            nid for nid, sc in sorted(bm25.items(), key=lambda x: x[1], reverse=True) if sc > 0
        ]
        sym_ranked = [
            nid for nid, sc in sorted(sym.items(), key=lambda x: x[1], reverse=True) if sc > 0
        ]

        fused: dict[str, float] = {}
        for rank, nid in enumerate(bm25_ranked, start=1):
            fused[nid] = fused.get(nid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, nid in enumerate(sym_ranked, start=1):
            fused[nid] = fused.get(nid, 0.0) + 1.0 / (rrf_k + rank)

        ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        return ordered[:top_k]

    def retrieve(
        self,
        query: str,
        top_k_seeds: int = 2,
        max_hops: int = 2,
        max_chunks: int = 10,
    ) -> GraphRetrievalResult:
        ranked_seeds = self._rank_seeds_rrf(query, top_k=top_k_seeds)
        seed_ids = [nid for nid, _ in ranked_seeds]

        best_entry: dict[str, tuple[int, str, float]] = {}
        queue: deque[tuple[str, int, str, float]] = deque()

        for nid, base_rrf in ranked_seeds:
            best_entry[nid] = (0, f"SEED({nid})", base_rrf)
            queue.append((nid, 0, f"SEED({nid})", base_rrf))

        while queue:
            curr_id, hop, path_str, curr_score = queue.popleft()
            if hop >= max_hops:
                continue

            for _, neighbor_id, edge_attrs in self.graph.out_edges(curr_id, data=True):
                rel = edge_attrs.get("relation", "")
                if rel not in SEMANTIC_TRAVERSAL_RELATIONS:
                    continue

                next_hop = hop + 1
                next_score = round(curr_score * (0.75**next_hop), 6)
                next_path = f"{path_str} --[{rel}]--> {neighbor_id}"

                prev = best_entry.get(neighbor_id)
                if prev is None or next_hop < prev[0] or (
                    next_hop == prev[0] and next_score > prev[2]
                ):
                    best_entry[neighbor_id] = (next_hop, next_path, next_score)
                    queue.append((neighbor_id, next_hop, next_path, next_score))

        sorted_nodes = sorted(
            best_entry.items(),
            key=lambda item: (item[1][0], -item[1][2], item[0]),
        )[:max_chunks]

        chunks: list[RetrievedCodeChunk] = []
        for nid, (hop, rel_path, score) in sorted_nodes:
            attrs = self.graph.nodes[nid]
            chunks.append(
                RetrievedCodeChunk(
                    node_id=nid,
                    kind=attrs["kind"],
                    qualified_name=attrs["qualified_name"],
                    citation=f"{attrs['file_path']}:{attrs['start_line']}-{attrs['end_line']}",
                    hop=hop,
                    relation_path=rel_path,
                    rrf_score=round(score, 6),
                    signature=attrs["signature"],
                    docstring=attrs.get("docstring", ""),
                    source_code=attrs["source_code"],
                )
            )

        return GraphRetrievalResult(
            query=query,
            seed_nodes=seed_ids,
            total_chunks=len(chunks),
            max_hops=max_hops,
            chunks=chunks,
        )


def main() -> None:
    codebase_dir = write_sample_codebase()
    graph = AstCodeGraphBuilder(codebase_dir).build()
    retriever = HybridGraphRetriever(graph)

    queries = [
        "Como o process_settlement valida o token HMAC e garante idempotencia antes de persistir no ledger?",
        "O que acontece durante um refund_settlement e qual metodo de transacao do BaseRepository e acionado?",
    ]

    for query in queries:
        result = retriever.retrieve(query, top_k_seeds=1, max_hops=2, max_chunks=8)
        print("\n" + "=" * 84)
        print(f"QUERY: {result.query}")
        print(f"SEEDS RRF: {result.seed_nodes} | CHUNKS RECUPERADOS: {result.total_chunks}")
        print("=" * 84)
        for chunk in result.chunks:
            print(
                f"  [Hop {chunk.hop} | RRF={chunk.rrf_score:.5f}] "
                f"{chunk.citation:<22} | {chunk.relation_path}"
            )

    sample_out = ARTIFACTS_DIR / "sample_retrieval.json"
    sample_out.parent.mkdir(parents=True, exist_ok=True)
    last_res = retriever.retrieve(queries[0], top_k_seeds=1, max_hops=2, max_chunks=8)
    sample_out.write_text(
        json.dumps(last_res.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResultado estruturado salvo em: {sample_out}")


if __name__ == "__main__":
    main()
