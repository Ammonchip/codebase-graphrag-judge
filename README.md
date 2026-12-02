# Codebase GraphRAG & LLM-as-a-Judge (tree-sitter + NetworkX + LangGraph)

Pipeline de **GraphRAG** para análise arquitetural multi-arquivo de código-fonte construído com parsing **AST via `tree-sitter`**, grafo direcionado de dependências em **NetworkX**, recuperação híbrida **BM25 + Symbol Match via Reciprocal Rank Fusion (RRF)** com expansão **Multi-Hop**, orquestração com verificação determinística de citações em **LangGraph** e avaliação calibrada **LLM-as-a-Judge** em **Pydantic v2**.

---

## Arquitetura do Pipeline GraphRAG

```mermaid
flowchart TD
    Code[(Repositório Python<br/>models · security · ledger · processor)] --> AST[step1_ast_graph_builder.py<br/>tree-sitter-python AST]
    AST --> Graph[(NetworkX DiGraph<br/>CONTAINS · DEFINES_METHOD · INHERITS · IMPORTS · CALLS)]

    Query([Pergunta Arquitetural]) --> Retrieve[Node: retrieve<br/>BM25 + Symbol RRF + 2-Hop BFS]
    Graph --> Retrieve
    Retrieve -->|Subgrafo AST + Citações arquivo:inicio-fim| Synth[Node: synthesize<br/>LLM OpenAI-Compatible / NVIDIA NIM]
    Synth --> Verify{Node: verify_citations<br/>Citações ∈ Subgrafo AST?}

    Verify -->|Inválida e retry < 2| Synth
    Verify -->|100% Grounded| Out([GraphRAGAnswer + Call Chain Trace])
    Out --> Judge[step4_llm_judge_eval.py<br/>Context Recall · Citation Grounding · Faithfulness]
```

---

## Decisões de Engenharia

1. **Indexação AST Estrutural (`tree-sitter-python`):** Extrai símbolos em granularidade de `module`, `class`, `function` e `method` com offsets exatos de linha (`start_line`-`end_line`), docstrings e chamadas internas, evitando cortes arbitrários de *chunking* por tamanho fixo de caracteres.
2. **Resolução Semântica Cross-File (`NetworkX`):** Conecta definições e chamadas entre arquivos (`CALLS`, `INHERITS`, `DEFINES_METHOD`, `IMPORTS`), permitindo atravessar fluxos completos de execução (`Hop 0` → `Hop 1` → `Hop 2`).
3. **Recuperação Híbrida com RRF + Expansão Multi-Hop:** Tokeniza identificadores `snake_case` e `CamelCase`, combina ranqueamento lexical **BM25** e casamento exato de símbolos via **Reciprocal Rank Fusion (RRF)** e expande os vizinhos semânticos até `max_hops=2`.
4. **Verificação Determinística de Citações (`LangGraph`):** O grafo valida se toda referência `[arquivo.py:inicio-fim]` gerada pelo modelo pertence ao subgrafo recuperado, acionando autocorreção caso detecte citações fora do contexto.
5. **Avaliação Calibrada (`LLM-as-a-Judge` + Controle Negativo):** Mede *Context Recall*, *Citation Grounding*, *Faithfulness* e *Multi-Hop Reasoning*, incluindo um caso adversarial com alucinação sintética (`JWT RS256 / OAuth2 / Redis`) para comprovar a sensibilidade do juiz.

---

## Estrutura Incremental do Projeto

| Arquivo | Etapa | Descrição |
| :--- | :--- | :--- |
| `step1_ast_graph_builder.py` | Passo 1 | Parser `tree-sitter-python` e construtor do grafo direcionado `NetworkX` com exportação em `artifacts/code_graph.json`. |
| `step2_hybrid_graph_retriever.py` | Passo 2 | Recuperador híbrido (BM25 + Symbol Match via RRF) com expansão BFS multi-hop e formatação de contexto AST. |
| `step3_graphrag_agent.py` | Passo 3 | Grafo LangGraph (`retrieve` → `synthesize` → `verify_citations`) com saída estruturada `GraphRAGAnswer`. |
| `step4_llm_judge_eval.py` | Passo 4 | Suíte de avaliação determinística (`pytest` / CLI) e **LLM-as-a-Judge** com calibração adversarial (`--live`). |

---

## Configuração e Execução

### 1. Instalação de Dependências

```bash
uv sync
cp .env.example .env
# Edite .env e preencha NVIDIA_API_KEY
```

### 2. Indexar Grafo AST e Testar Recuperação Multi-Hop (Passos 1 e 2)

```bash
uv run --env-file .env step1_ast_graph_builder.py
uv run --env-file .env step2_hybrid_graph_retriever.py
```

### 3. Executar Agente GraphRAG com Verificação de Citações (Passo 3)

```bash
uv run --env-file .env step3_graphrag_agent.py
```

### 4. Executar Suíte de Avaliação e LLM-as-a-Judge (Passo 4)

Testes determinísticos offline (invariantes do grafo AST, Context Recall = 1.0 e guarda de citações):

```bash
uv run pytest -v step4_llm_judge_eval.py
```

Avaliação completa incluindo **LLM-as-a-Judge** e controle adversarial *live* no NVIDIA NIM:

```bash
uv run --env-file .env step4_llm_judge_eval.py --live --output eval_report.json
```
