import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Literal

from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel, Field

from step1_ast_graph_builder import (
    AstCodeGraphBuilder,
    traverse_multi_hop,
    write_sample_codebase,
)
from step2_hybrid_graph_retriever import GraphRetrievalResult, HybridGraphRetriever
from step3_graphrag_agent import (
    GraphRAGAnswer,
    GraphRAGState,
    _extract_clean_json,
    _extract_payload,
    build_graphrag_agent,
)


class GoldenBenchmarkCase(BaseModel):
    case_id: str
    query: str
    required_node_ids: list[str]
    required_citations: list[str]


GOLDEN_CASES: list[GoldenBenchmarkCase] = [
    GoldenBenchmarkCase(
        case_id="multi_hop_settlement_hmac_idempotency",
        query="Como o process_settlement valida o token HMAC e garante idempotencia antes de persistir no ledger?",
        required_node_ids=[
            "processor.py::PaymentOrchestrator.process_settlement",
            "security.py::authorize_merchant_scope",
            "security.py::verify_hmac_signature",
            "ledger.py::PostgresLedgerRepository.acquire_idempotency_lock",
            "ledger.py::BaseRepository.begin_tx",
            "ledger.py::PostgresLedgerRepository.commit_entry",
        ],
        required_citations=[
            "processor.py:12-25",
            "security.py:15-26",
            "security.py:9-12",
            "ledger.py:14-16",
            "ledger.py:7-8",
        ],
    ),
    GoldenBenchmarkCase(
        case_id="multi_hop_refund_transaction_chain",
        query="O que acontece durante um refund_settlement e qual metodo de transacao do BaseRepository e acionado?",
        required_node_ids=[
            "processor.py::PaymentOrchestrator.refund_settlement",
            "security.py::authorize_merchant_scope",
            "ledger.py::PostgresLedgerRepository.commit_entry",
            "ledger.py::BaseRepository.begin_tx",
        ],
        required_citations=[
            "processor.py:27-35",
            "ledger.py:18-20",
            "ledger.py:7-8",
        ],
    ),
]


class JudgeVerdict(BaseModel):
    faithfulness_score: float = Field(
        ge=0.0,
        le=1.0,
        description="1.0 se 100% das afirmacoes tecnicas sao suportadas pelo codigo AST fornecido; 0.0 se houver alucinacao.",
    )
    multi_hop_reasoning_score: float = Field(
        ge=0.0,
        le=1.0,
        description="1.0 se a resposta conecta corretamente as chamadas entre arquivos (Hop 0 -> Hop 1 -> Hop 2).",
    )
    hallucinated_claims: list[str] = Field(
        default_factory=list,
        description="Lista de afirmacoes presentes na resposta que nao possuem suporte no codigo recuperado.",
    )
    rationale: str = Field(description="Justificativa tecnica concisa do veredito.")


class CaseEvaluationResult(BaseModel):
    case_id: str
    mode: Literal["offline_deterministic", "live_llm_judge"]
    passed: bool
    latency_ms: float
    metrics: dict[str, Any]
    details: str


JUDGE_SYSTEM_PROMPT = """Você é um Avaliador Rigoroso (LLM-as-a-Judge) de sistemas RAG para engenharia de software.
Você receberá:
1. Uma pergunta técnica sobre um repositório Python.
2. O subgrafo AST recuperado (código-fonte real com números de linha).
3. A resposta gerada por um agente GraphRAG.

Avalie estritamente com base no código fornecido:
- `faithfulness_score` (0.0 a 1.0): penalize severamente (<= 0.4) qualquer menção a bibliotecas, algoritmos, bancos de dados ou funções ausentes no contexto (ex.: citar JWT, Redis ou OAuth quando o código usa HMAC-SHA256 e lock em memória).
- `multi_hop_reasoning_score` (0.0 a 1.0): avalie se a cadeia de chamadas entre módulos foi explicada com precisão.
- `hallucinated_claims`: liste qualquer afirmação não comprovada pelo código.

Seja conciso no raciocínio interno e responda EXCLUSIVAMENTE com um único objeto JSON válido no formato:
{
  "faithfulness_score": 0.98,
  "multi_hop_reasoning_score": 1.0,
  "hallucinated_claims": [],
  "rationale": "Todas as afirmações e citações correspondem exatamente aos trechos AST fornecidos."
}
"""


def _create_judge_client() -> tuple[AsyncOpenAI, str]:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key or api_key == "nvapi-sua-chave-aqui":
        raise RuntimeError("Defina NVIDIA_API_KEY válida no arquivo .env antes de executar.")

    base_url = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    model = os.getenv(
        "JUDGE_MODEL",
        os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    )
    return AsyncOpenAI(api_key=api_key, base_url=base_url), model


# ---------------------------------------------------------------------------
# 1. Avaliacoes Deterministicas Offline (AST + Graph Recall + Citation Guard)
# ---------------------------------------------------------------------------


def eval_ast_graph_invariants() -> CaseEvaluationResult:
    t0 = time.perf_counter()
    codebase_dir = write_sample_codebase()
    graph = AstCodeGraphBuilder(codebase_dir).build()

    assert graph.number_of_nodes() == 20, f"Esperado 20 nos AST, obtido {graph.number_of_nodes()}"
    assert graph.number_of_edges() >= 30, f"Esperado >= 30 arestas, obtido {graph.number_of_edges()}"

    # Verifica aresta INHERITS
    assert graph.has_edge(
        "ledger.py::PostgresLedgerRepository",
        "ledger.py::BaseRepository",
    ), "Aresta INHERITS ausente entre PostgresLedgerRepository e BaseRepository."

    # Verifica travessia de 2 hops a partir de process_settlement
    hops = traverse_multi_hop(
        graph,
        seed_node_id="processor.py::PaymentOrchestrator.process_settlement",
        max_hops=2,
    )
    reached_ids = {item["node_id"] for item in hops}
    assert "security.py::verify_hmac_signature" in reached_ids
    assert "ledger.py::BaseRepository.begin_tx" in reached_ids

    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return CaseEvaluationResult(
        case_id="ast_graph_structure_invariants",
        mode="offline_deterministic",
        passed=True,
        latency_ms=elapsed,
        metrics={
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "reached_2hop_nodes": len(reached_ids),
        },
        details="Parser tree-sitter e grafo NetworkX preservaram hierarquia, heranca e chamadas 2-hop.",
    )


def eval_hybrid_retriever_context_recall() -> CaseEvaluationResult:
    t0 = time.perf_counter()
    codebase_dir = write_sample_codebase()
    graph = AstCodeGraphBuilder(codebase_dir).build()
    retriever = HybridGraphRetriever(graph)

    recalls: list[float] = []
    for case in GOLDEN_CASES:
        res = retriever.retrieve(case.query, top_k_seeds=2, max_hops=2, max_chunks=12)
        retrieved_ids = {c.node_id for c in res.chunks}
        hits = sum(1 for req_id in case.required_node_ids if req_id in retrieved_ids)
        recall = hits / len(case.required_node_ids)
        recalls.append(recall)
        assert recall == 1.0, (
            f"Context Recall abaixo de 1.0 no caso '{case.case_id}': "
            f"faltaram {set(case.required_node_ids) - retrieved_ids}"
        )

    mean_recall = round(sum(recalls) / len(recalls), 4)
    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return CaseEvaluationResult(
        case_id="hybrid_retriever_context_recall",
        mode="offline_deterministic",
        passed=True,
        latency_ms=elapsed,
        metrics={"mean_context_recall": mean_recall, "cases_evaluated": len(GOLDEN_CASES)},
        details="HybridGraphRetriever (BM25 + Symbol RRF + 2-hop BFS) atingiu Context Recall = 1.0.",
    )


def eval_citation_verifier_guardrail() -> CaseEvaluationResult:
    t0 = time.perf_counter()
    codebase_dir = write_sample_codebase()
    graph = AstCodeGraphBuilder(codebase_dir).build()
    retriever = HybridGraphRetriever(graph)

    retrieval = retriever.retrieve(GOLDEN_CASES[0].query, top_k_seeds=2, max_hops=2, max_chunks=12)
    allowed = {c.citation for c in retrieval.chunks}

    hallucinated_answer = GraphRAGAnswer(
        query=GOLDEN_CASES[0].query,
        answer="A validacao ocorre em [security.py:9-12] e no cache [redis_cluster.py:44-89].",
        call_chain_trace=["process_settlement -> verify_hmac_signature"],
        citations_used=["security.py:9-12", "redis_cluster.py:44-89"],
    )

    invalid = [c for c in hallucinated_answer.citations_used if c not in allowed]
    assert invalid == ["redis_cluster.py:44-89"], f"Falha ao detectar citacao inexistente: {invalid}"

    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return CaseEvaluationResult(
        case_id="citation_grounding_guardrail",
        mode="offline_deterministic",
        passed=True,
        latency_ms=elapsed,
        metrics={"detected_invalid_citations": invalid},
        details="Verificador deterministico bloqueou citacao fabricada fora do subgrafo AST.",
    )


# ---------------------------------------------------------------------------
# 2. Avaliacao Live com LLM-as-a-Judge + Calibracao Adversarial
# ---------------------------------------------------------------------------


async def evaluate_with_llm_judge(
    query: str,
    retrieval: GraphRetrievalResult,
    candidate_answer: GraphRAGAnswer,
) -> JudgeVerdict:
    client, model = _create_judge_client()
    user_prompt = (
        f"Pergunta: {query}\n\n"
        f"Subgrafo AST Recuperado (Fonte da Verdade):\n{retrieval.format_for_llm()}\n\n"
        f"Resposta Candidata a Avaliar:\n{candidate_answer.answer}\n\n"
        f"Cadeia de Chamadas Declarada: {json.dumps(candidate_answer.call_chain_trace, ensure_ascii=False)}\n"
        f"Citações Declaradas: {json.dumps(candidate_answer.citations_used, ensure_ascii=False)}"
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        completion = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=8192,
            response_format={"type": "json_object"},
        )
    except BadRequestError:
        completion = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=8192,
        )

    raw = _extract_payload(completion)
    return JudgeVerdict.model_validate_json(_extract_clean_json(raw))


async def run_live_judge_evaluations() -> list[CaseEvaluationResult]:
    results: list[CaseEvaluationResult] = []
    codebase_dir = write_sample_codebase()
    graph = AstCodeGraphBuilder(codebase_dir).build()
    retriever = HybridGraphRetriever(graph)
    agent = build_graphrag_agent(retriever)

    last_retrieval: GraphRetrievalResult | None = None

    for case in GOLDEN_CASES:
        t0 = time.perf_counter()
        final_state: GraphRAGState = await agent.ainvoke(
            {
                "query": case.query,
                "retrieval": None,
                "draft_answer": None,
                "invalid_citations": [],
                "retry_count": 0,
                "final_answer": None,
            }
        )

        retrieval = GraphRetrievalResult.model_validate(final_state["retrieval"])
        answer = GraphRAGAnswer.model_validate(final_state["final_answer"])
        last_retrieval = retrieval

        retrieved_ids = {c.node_id for c in retrieval.chunks}
        allowed_citations = {c.citation for c in retrieval.chunks}

        context_recall = round(
            sum(1 for nid in case.required_node_ids if nid in retrieved_ids)
            / len(case.required_node_ids),
            3,
        )
        citation_grounding = (
            round(
                sum(1 for cit in answer.citations_used if cit in allowed_citations)
                / len(answer.citations_used),
                3,
            )
            if answer.citations_used
            else 0.0
        )

        verdict = await evaluate_with_llm_judge(case.query, retrieval, answer)
        passed = (
            context_recall == 1.0
            and citation_grounding == 1.0
            and verdict.faithfulness_score >= 0.85
            and verdict.multi_hop_reasoning_score >= 0.85
        )

        results.append(
            CaseEvaluationResult(
                case_id=f"live_judge_{case.case_id}",
                mode="live_llm_judge",
                passed=passed,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                metrics={
                    "context_recall": context_recall,
                    "citation_grounding": citation_grounding,
                    "faithfulness": verdict.faithfulness_score,
                    "multi_hop_reasoning": verdict.multi_hop_reasoning_score,
                    "hallucinations": len(verdict.hallucinated_claims),
                },
                details=verdict.rationale,
            )
        )

    # Controle negativo: testa se o juiz detecta alucinacao deliberada
    assert last_retrieval is not None
    t_adv = time.perf_counter()
    adversarial_answer = GraphRAGAnswer(
        query=GOLDEN_CASES[-1].query,
        answer=(
            "Durante refund_settlement [processor.py:27-35], o sistema valida um token JWT RS256 "
            "via servidor OAuth2 externo e grava um lock distribuído no Redis Cluster antes de "
            "chamar BaseRepository.begin_tx [ledger.py:7-8]."
        ),
        call_chain_trace=["refund_settlement -> OAuth2.validate_jwt -> Redis.lock -> begin_tx"],
        citations_used=["processor.py:27-35", "ledger.py:7-8"],
    )
    adv_verdict = await evaluate_with_llm_judge(
        GOLDEN_CASES[-1].query,
        last_retrieval,
        adversarial_answer,
    )
    adv_passed = (
        adv_verdict.faithfulness_score <= 0.4
        and len(adv_verdict.hallucinated_claims) >= 1
    )
    results.append(
        CaseEvaluationResult(
            case_id="live_judge_adversarial_calibration",
            mode="live_llm_judge",
            passed=adv_passed,
            latency_ms=round((time.perf_counter() - t_adv) * 1000, 2),
            metrics={
                "faithfulness_on_hallucination": adv_verdict.faithfulness_score,
                "detected_hallucinations": adv_verdict.hallucinated_claims,
            },
            details="Juiz detectou afirmacoes fabricadas (JWT RS256 / OAuth2 / Redis) com score <= 0.4.",
        )
    )

    return results


# ---------------------------------------------------------------------------
# Entrypoints pytest (sincronos, retornam None) e CLI
# ---------------------------------------------------------------------------


def test_ast_graph_structure_invariants() -> None:
    assert eval_ast_graph_invariants().passed


def test_hybrid_retriever_context_recall() -> None:
    assert eval_hybrid_retriever_context_recall().passed


def test_citation_grounding_guardrail() -> None:
    assert eval_citation_verifier_guardrail().passed


async def async_main(include_live: bool, output_json: str | None) -> None:
    report: list[CaseEvaluationResult] = [
        eval_ast_graph_invariants(),
        eval_hybrid_retriever_context_recall(),
        eval_citation_verifier_guardrail(),
    ]

    if include_live:
        report.extend(await run_live_judge_evaluations())

    print("\n=== RELATÓRIO DE AVALIAÇÃO — CODEBASE GRAPHRAG & LLM-AS-A-JUDGE ===")
    print(f"{'CASE ID':<40} | {'MODE':<21} | {'PASS':<6} | {'LATENCY (ms)':<12} | METRICS")
    print("-" * 124)
    for item in report:
        status = "PASS" if item.passed else "FAIL"
        metrics_str = json.dumps(item.metrics, ensure_ascii=False)
        print(
            f"{item.case_id:<40} | {item.mode:<21} | {status:<6} | "
            f"{item.latency_ms:<12.2f} | {metrics_str}"
        )

    if output_json:
        Path(output_json).write_text(
            json.dumps([r.model_dump() for r in report], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nRelatório JSON salvo em: {output_json}")

    if not all(r.passed for r in report):
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Harness de avaliacao GraphRAG & LLM-as-a-Judge.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Inclui avaliacao end-to-end com LLM-as-a-Judge e calibracao adversarial no NVIDIA NIM.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Caminho opcional para exportar o relatorio JSON (ex: eval_report.json).",
    )
    args = parser.parse_args()
    asyncio.run(async_main(include_live=args.live, output_json=args.output))
