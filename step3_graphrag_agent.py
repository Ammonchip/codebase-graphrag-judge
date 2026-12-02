import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel, Field

from step1_ast_graph_builder import (
    ARTIFACTS_DIR,
    AstCodeGraphBuilder,
    write_sample_codebase,
)
from step2_hybrid_graph_retriever import GraphRetrievalResult, HybridGraphRetriever


class GraphRAGAnswer(BaseModel):
    query: str
    answer: str = Field(
        description="Resposta tecnica detalhada explicando o fluxo entre arquivos com citacoes [arquivo:inicio-fim]."
    )
    call_chain_trace: list[str] = Field(
        default_factory=list,
        description="Sequencia ordenada de chamadas/dependencias atravessadas (ex: 'PaymentOrchestrator.process_settlement -> authorize_merchant_scope -> verify_hmac_signature').",
    )
    citations_used: list[str] = Field(
        default_factory=list,
        description="Lista exata das citacoes no formato 'arquivo.py:inicio-fim' extraidas exclusivamente do contexto fornecido.",
    )


class GraphRAGState(TypedDict):
    query: str
    retrieval: dict[str, Any] | None
    draft_answer: dict[str, Any] | None
    invalid_citations: list[str]
    retry_count: int
    final_answer: dict[str, Any] | None


SYSTEM_PROMPT = """Você é um Arquiteto de Software Sênior especializado em análise estática de código e rastreamento de dependências multi-arquivo.
Responda à pergunta do usuário baseando-se EXCLUSIVAMENTE nos trechos de código AST e caminhos de grafo fornecidos.

Regras estritas:
1. Rastreie explicitamente o fluxo entre os arquivos e hops (Hop 0 -> Hop 1 -> Hop 2), nomeando classes, métodos e funções reais.
2. Toda afirmação técnica sobre o código deve incluir a citação exata no formato `[arquivo.py:linha_inicial-linha_final]` exatamente como aparece nos cabeçalhos de contexto.
3. Nunca invente arquivos, funções ou intervalos de linhas que não estejam no contexto recuperado.
4. Seja conciso no raciocínio interno e retorne EXCLUSIVAMENTE um único objeto JSON válido no formato abaixo:

{
  "query": "pergunta original",
  "answer": "Explicação técnica completa com citações inline [arquivo.py:10-20].",
  "call_chain_trace": [
    "Classe.metodo_origem -> funcao_hop1 -> funcao_hop2"
  ],
  "citations_used": [
    "arquivo1.py:10-20",
    "arquivo2.py:5-12"
  ]
}
"""


def _create_llm_client() -> tuple[AsyncOpenAI, str]:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key or api_key == "nvapi-sua-chave-aqui":
        raise RuntimeError("Defina NVIDIA_API_KEY válida no arquivo .env antes de executar.")

    base_url = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    model = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    return AsyncOpenAI(api_key=api_key, base_url=base_url), model


def _extract_clean_json(raw_text: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _extract_payload(completion: Any) -> str:
    choice = completion.choices[0]
    message = choice.message
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content

    reasoning = getattr(message, "reasoning_content", None)
    if not reasoning and getattr(message, "model_extra", None):
        reasoning = message.model_extra.get("reasoning_content")
    if isinstance(reasoning, str) and "{" in reasoning and "}" in reasoning:
        return reasoning

    raise RuntimeError(f"LLM retornou resposta vazia (finish_reason={choice.finish_reason}).")


def build_graphrag_agent(retriever: HybridGraphRetriever):
    """Monta o grafo LangGraph: retrieve -> synthesize -> verify_citations."""

    async def retrieve_node(state: GraphRAGState) -> dict[str, Any]:
        res = retriever.retrieve(
            state["query"],
            top_k_seeds=2,
            max_hops=2,
            max_chunks=12,
        )
        print(
            f"[RETRIEVE] Seeds={res.seed_nodes} | "
            f"Chunks={res.total_chunks} | "
            f"Citações disponíveis={[c.citation for c in res.chunks]}"
        )
        return {"retrieval": res.model_dump()}

    async def synthesize_node(state: GraphRAGState) -> dict[str, Any]:
        retrieval = GraphRetrievalResult.model_validate(state["retrieval"])
        client, model = _create_llm_client()

        correction_note = ""
        if state["invalid_citations"]:
            valid_list = [c.citation for c in retrieval.chunks]
            correction_note = (
                f"\n\nATENÇÃO — CORREÇÃO OBRIGATÓRIA DE CITAÇÕES:\n"
                f"Na tentativa anterior você usou citações inexistentes no contexto: {state['invalid_citations']}.\n"
                f"Substitua-as usando APENAS valores desta lista válida: {valid_list}."
            )

        user_prompt = (
            f"Pergunta do usuário: {state['query']}\n\n"
            f"Subgrafo AST recuperado:\n{retrieval.format_for_llm()}"
            f"{correction_note}"
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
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
        parsed = GraphRAGAnswer.model_validate_json(_extract_clean_json(raw))
        parsed.query = state["query"]

        return {
            "draft_answer": parsed.model_dump(),
            "retry_count": state["retry_count"] + 1,
        }

    def verify_citations_node(state: GraphRAGState) -> dict[str, Any]:
        retrieval = GraphRetrievalResult.model_validate(state["retrieval"])
        draft = GraphRAGAnswer.model_validate(state["draft_answer"])
        allowed_citations = {c.citation for c in retrieval.chunks}

        inline_citations = set(re.findall(r"[a-zA-Z0-9_]+\.py:\d+-\d+", draft.answer))
        declared_citations = set(draft.citations_used)
        all_found = declared_citations | inline_citations

        invalid = sorted(c for c in all_found if c not in allowed_citations)
        if not invalid:
            # Garante que citations_used contenha todas as citacoes validas usadas na resposta
            merged_valid = sorted(all_found & allowed_citations)
            draft.citations_used = merged_valid
            print(f"[VERIFY] Citações 100% válidas: {merged_valid}")
            return {
                "invalid_citations": [],
                "final_answer": draft.model_dump(),
            }

        print(f"[VERIFY] Citações fora do contexto detectadas: {invalid} (retry={state['retry_count']})")
        if state["retry_count"] >= 2:
            # Sanitiza mantendo apenas citacoes validas se esgotar retries
            draft.citations_used = sorted(all_found & allowed_citations)
            return {
                "invalid_citations": invalid,
                "final_answer": draft.model_dump(),
            }

        return {"invalid_citations": invalid}

    def route_after_verify(state: GraphRAGState) -> Literal["synthesize", "__end__"]:
        if state.get("final_answer") is not None:
            return END
        return "synthesize"

    graph = StateGraph(GraphRAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("verify_citations", verify_citations_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", "verify_citations")
    graph.add_conditional_edges(
        "verify_citations",
        route_after_verify,
        {
            "synthesize": "synthesize",
            END: END,
        },
    )

    return graph.compile()


async def run_benchmark_queries() -> list[dict[str, Any]]:
    codebase_dir = write_sample_codebase()
    graph = AstCodeGraphBuilder(codebase_dir).build()
    retriever = HybridGraphRetriever(graph)
    app = build_graphrag_agent(retriever)

    queries = [
        "Como o process_settlement valida o token HMAC e garante idempotencia antes de persistir no ledger?",
        "O que acontece durante um refund_settlement e qual metodo de transacao do BaseRepository e acionado?",
    ]

    outputs: list[dict[str, Any]] = []
    for query in queries:
        print("\n" + "=" * 88)
        print(f"QUERY: {query}")
        print("=" * 88)

        final_state: GraphRAGState = await app.ainvoke(
            {
                "query": query,
                "retrieval": None,
                "draft_answer": None,
                "invalid_citations": [],
                "retry_count": 0,
                "final_answer": None,
            }
        )

        ans = GraphRAGAnswer.model_validate(final_state["final_answer"])
        print("\n--- Cadeia de Chamadas (Multi-Hop) ---")
        for step in ans.call_chain_trace:
            print(f"  • {step}")

        print("\n--- Resposta Fundamentada ---")
        print(ans.answer)
        print(f"\nCitações Verificadas: {ans.citations_used}")

        outputs.append(
            {
                "query": query,
                "retrieval": final_state["retrieval"],
                "answer": ans.model_dump(),
            }
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / "graphrag_answers.json"
    out_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRespostas e subgrafos salvos em: {out_path}")
    return outputs


if __name__ == "__main__":
    asyncio.run(run_benchmark_queries())
