import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

import networkx as nx
import tree_sitter_python as tspython
from pydantic import BaseModel, Field
from tree_sitter import Language, Node, Parser

BASE_DIR = Path(__file__).parent
FIXTURES_DIR = BASE_DIR / "fixtures" / "payment_service"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

NodeKind = Literal["module", "class", "function", "method"]
EdgeRelation = Literal["CONTAINS", "DEFINES_METHOD", "INHERITS", "IMPORTS", "CALLS"]


# ---------------------------------------------------------------------------
# Codebase Multi-Arquivo de Referencia (cenarios multi-hop cross-file)
# ---------------------------------------------------------------------------

FIXTURE_FILES: dict[str, str] = {
    "models.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class PaymentRequest:
    transaction_id: str
    merchant_id: str
    amount_cents: int
    currency: str


@dataclass(frozen=True)
class LedgerEntry:
    entry_id: str
    transaction_id: str
    amount_cents: int
    status: str


@dataclass(frozen=True)
class AuditEvent:
    event_type: str
    transaction_id: str
    signature_valid: bool
''',
    "security.py": '''import hashlib
import hmac


class TokenExpiredError(Exception):
    """Disparada quando o token HMAC do comerciante expirou ou possui assinatura invalida."""


def verify_hmac_signature(payload: bytes, signature: str, secret: str) -> bool:
    """Calcula HMAC-SHA256 e compara em tempo constante contra spoofing."""
    expected = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def authorize_merchant_scope(token: str, required_scope: str) -> str:
    """Valida formato do token, verifica assinatura HMAC e retorna o merchant_id."""
    parts = token.split(":")
    if len(parts) != 3:
        raise TokenExpiredError("Formato de token invalido.")
    merchant_id, scope, signature = parts
    if scope != required_scope:
        raise TokenExpiredError(f"Escopo insuficiente: esperado {required_scope}.")
    payload = f"{merchant_id}:{scope}".encode("utf-8")
    if not verify_hmac_signature(payload, signature, secret="prod-kms-key-2026"):
        raise TokenExpiredError("Assinatura HMAC invalida.")
    return merchant_id
''',
    "ledger.py": '''from models import AuditEvent, LedgerEntry


class BaseRepository:
    """Classe base com controle transacional e politicas de retry."""

    def begin_tx(self, tx_id: str) -> str:
        return f"tx-session-{tx_id}"


class PostgresLedgerRepository(BaseRepository):
    """Implementacao concreta de persistencia no ledger financeiro."""

    def acquire_idempotency_lock(self, transaction_id: str) -> bool:
        session = self.begin_tx(transaction_id)
        return bool(session)

    def commit_entry(self, entry: LedgerEntry) -> LedgerEntry:
        self.begin_tx(entry.transaction_id)
        return entry


def emit_compliance_event(entry: LedgerEntry) -> AuditEvent:
    """Gera evento imutavel de auditoria apos confirmacao no ledger."""
    return AuditEvent(
        event_type="SETTLEMENT_COMMITTED",
        transaction_id=entry.transaction_id,
        signature_valid=True,
    )
''',
    "processor.py": '''from ledger import PostgresLedgerRepository, emit_compliance_event
from models import LedgerEntry, PaymentRequest
from security import authorize_merchant_scope


class PaymentOrchestrator:
    """Orquestra autenticacao, idempotencia, persistencia e trilha de auditoria."""

    def __init__(self, repo: PostgresLedgerRepository) -> None:
        self.repo = repo

    def process_settlement(self, req: PaymentRequest, token: str) -> LedgerEntry:
        authorize_merchant_scope(token, required_scope="settlement:write")
        if not self.repo.acquire_idempotency_lock(req.transaction_id):
            raise RuntimeError("Transacao duplicada bloqueada pelo lock de idempotencia.")

        entry = LedgerEntry(
            entry_id=f"led-{req.transaction_id}",
            transaction_id=req.transaction_id,
            amount_cents=req.amount_cents,
            status="SETTLED",
        )
        committed = self.repo.commit_entry(entry)
        emit_compliance_event(committed)
        return committed

    def refund_settlement(self, transaction_id: str, token: str) -> LedgerEntry:
        authorize_merchant_scope(token, required_scope="settlement:refund")
        reversal = LedgerEntry(
            entry_id=f"rev-{transaction_id}",
            transaction_id=transaction_id,
            amount_cents=0,
            status="REFUNDED",
        )
        return self.repo.commit_entry(reversal)
''',
}


class CodeSymbolNode(BaseModel):
    node_id: str
    kind: NodeKind
    name: str
    qualified_name: str
    file_path: str
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""
    source_code: str


class CodeDependencyEdge(BaseModel):
    source: str
    target: str
    relation: EdgeRelation


class CodeGraphArtifact(BaseModel):
    root_dir: str
    node_count: int
    edge_count: int
    nodes: list[CodeSymbolNode]
    edges: list[CodeDependencyEdge]


def write_sample_codebase() -> Path:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in FIXTURE_FILES.items():
        (FIXTURES_DIR / filename).write_text(content, encoding="utf-8")
    return FIXTURES_DIR


def _build_python_parser() -> Parser:
    py_lang = Language(tspython.language())
    try:
        return Parser(py_lang)
    except TypeError:
        parser = Parser()
        parser.set_language(py_lang)
        return parser


def _node_text(node: Node | None, source_bytes: bytes) -> str:
    if node is None:
        return ""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8")


def _extract_docstring(body_node: Node | None, source_bytes: bytes) -> str:
    if body_node is None or not body_node.named_children:
        return ""
    first_stmt = body_node.named_children[0]
    if first_stmt.type == "expression_statement" and first_stmt.named_children:
        expr = first_stmt.named_children[0]
        if expr.type == "string":
            raw = _node_text(expr, source_bytes).strip()
            return raw.strip('"""').strip("'''").strip()
    return ""


def _collect_call_names(body_node: Node | None, source_bytes: bytes) -> list[str]:
    """Percorre a sub-arvore AST de uma funcao/metodo coletando identificadores chamados."""
    if body_node is None:
        return []

    calls: list[str] = []
    stack: list[Node] = [body_node]
    while stack:
        curr = stack.pop()
        if curr.type == "call":
            func_node = curr.child_by_field_name("function")
            if func_node is not None:
                if func_node.type == "identifier":
                    calls.append(_node_text(func_node, source_bytes))
                elif func_node.type == "attribute":
                    attr_node = func_node.child_by_field_name("attribute")
                    if attr_node is not None:
                        calls.append(_node_text(attr_node, source_bytes))
        for child in reversed(curr.children):
            stack.append(child)
    return calls


class AstCodeGraphBuilder:
    def __init__(self, codebase_dir: Path) -> None:
        self.codebase_dir = codebase_dir
        self.parser = _build_python_parser()
        self.graph = nx.DiGraph()
        self.pending_imports: list[tuple[str, str]] = []
        self.pending_inherits: list[tuple[str, str]] = []
        self.pending_calls: list[tuple[str, str]] = []
        self.name_to_node_ids: dict[str, list[str]] = defaultdict(list)

    def build(self) -> nx.DiGraph:
        py_files = sorted(self.codebase_dir.glob("*.py"))
        for py_file in py_files:
            self._index_file(py_file)

        self._resolve_semantic_edges()
        return self.graph

    def _add_symbol(self, symbol: CodeSymbolNode) -> None:
        self.graph.add_node(symbol.node_id, **symbol.model_dump())
        self.name_to_node_ids[symbol.name].append(symbol.node_id)

    def _index_file(self, py_file: Path) -> None:
        source_bytes = py_file.read_bytes()
        source_text = source_bytes.decode("utf-8")
        tree = self.parser.parse(source_bytes)
        root = tree.root_node

        rel_name = py_file.name
        module_stem = py_file.stem
        module_id = rel_name

        self._add_symbol(
            CodeSymbolNode(
                node_id=module_id,
                kind="module",
                name=module_stem,
                qualified_name=module_stem,
                file_path=rel_name,
                start_line=1,
                end_line=max(1, len(source_text.splitlines())),
                signature=f"module {module_stem}",
                docstring=_extract_docstring(root, source_bytes),
                source_code=source_text,
            )
        )

        for child in root.named_children:
            if child.type == "import_from_statement":
                mod_node = child.child_by_field_name("module_name")
                imported_mod = _node_text(mod_node, source_bytes)
                if imported_mod:
                    self.pending_imports.append((module_id, f"{imported_mod}.py"))

            elif child.type == "import_statement":
                for sub in child.named_children:
                    if sub.type == "dotted_name":
                        imported_mod = _node_text(sub, source_bytes)
                        self.pending_imports.append((module_id, f"{imported_mod}.py"))

            elif child.type == "decorated_definition":
                inner = child.child_by_field_name("definition")
                if inner is not None:
                    self._handle_definition(
                        inner,
                        outer_node=child,
                        source_bytes=source_bytes,
                        module_id=module_id,
                        module_stem=module_stem,
                        rel_name=rel_name,
                    )
            else:
                self._handle_definition(
                    child,
                    outer_node=child,
                    source_bytes=source_bytes,
                    module_id=module_id,
                    module_stem=module_stem,
                    rel_name=rel_name,
                )

    def _handle_definition(
        self,
        node: Node,
        outer_node: Node,
        source_bytes: bytes,
        module_id: str,
        module_stem: str,
        rel_name: str,
    ) -> None:
        if node.type == "function_definition":
            fn_name = _node_text(node.child_by_field_name("name"), source_bytes)
            params = _node_text(node.child_by_field_name("parameters"), source_bytes)
            ret = _node_text(node.child_by_field_name("return_type"), source_bytes)
            sig = f"def {fn_name}{params}" + (f" -> {ret}" if ret else "")
            body = node.child_by_field_name("body")
            fn_id = f"{rel_name}::{fn_name}"

            self._add_symbol(
                CodeSymbolNode(
                    node_id=fn_id,
                    kind="function",
                    name=fn_name,
                    qualified_name=f"{module_stem}.{fn_name}",
                    file_path=rel_name,
                    start_line=outer_node.start_point[0] + 1,
                    end_line=outer_node.end_point[0] + 1,
                    signature=sig,
                    docstring=_extract_docstring(body, source_bytes),
                    source_code=_node_text(outer_node, source_bytes),
                )
            )
            self.graph.add_edge(module_id, fn_id, relation="CONTAINS")

            for callee in _collect_call_names(body, source_bytes):
                self.pending_calls.append((fn_id, callee))

        elif node.type == "class_definition":
            cls_name = _node_text(node.child_by_field_name("name"), source_bytes)
            super_node = node.child_by_field_name("superclasses")
            super_text = _node_text(super_node, source_bytes)
            sig = f"class {cls_name}{super_text}"
            body = node.child_by_field_name("body")
            cls_id = f"{rel_name}::{cls_name}"

            self._add_symbol(
                CodeSymbolNode(
                    node_id=cls_id,
                    kind="class",
                    name=cls_name,
                    qualified_name=f"{module_stem}.{cls_name}",
                    file_path=rel_name,
                    start_line=outer_node.start_point[0] + 1,
                    end_line=outer_node.end_point[0] + 1,
                    signature=sig,
                    docstring=_extract_docstring(body, source_bytes),
                    source_code=_node_text(outer_node, source_bytes),
                )
            )
            self.graph.add_edge(module_id, cls_id, relation="CONTAINS")

            if super_node is not None:
                for base in super_node.named_children:
                    if base.type == "identifier":
                        self.pending_inherits.append((cls_id, _node_text(base, source_bytes)))

            if body is not None:
                for member in body.named_children:
                    target_fn = (
                        member.child_by_field_name("definition")
                        if member.type == "decorated_definition"
                        else member
                    )
                    if target_fn is not None and target_fn.type == "function_definition":
                        m_name = _node_text(target_fn.child_by_field_name("name"), source_bytes)
                        m_params = _node_text(target_fn.child_by_field_name("parameters"), source_bytes)
                        m_ret = _node_text(target_fn.child_by_field_name("return_type"), source_bytes)
                        m_sig = f"def {m_name}{m_params}" + (f" -> {m_ret}" if m_ret else "")
                        m_body = target_fn.child_by_field_name("body")
                        m_id = f"{rel_name}::{cls_name}.{m_name}"

                        self._add_symbol(
                            CodeSymbolNode(
                                node_id=m_id,
                                kind="method",
                                name=m_name,
                                qualified_name=f"{module_stem}.{cls_name}.{m_name}",
                                file_path=rel_name,
                                start_line=member.start_point[0] + 1,
                                end_line=member.end_point[0] + 1,
                                signature=m_sig,
                                docstring=_extract_docstring(m_body, source_bytes),
                                source_code=_node_text(member, source_bytes),
                            )
                        )
                        self.graph.add_edge(cls_id, m_id, relation="DEFINES_METHOD")

                        for callee in _collect_call_names(m_body, source_bytes):
                            self.pending_calls.append((m_id, callee))

    def _resolve_semantic_edges(self) -> None:
        # 1. Arestas IMPORTS entre modulos internos
        for src_mod, target_mod in self.pending_imports:
            if self.graph.has_node(target_mod) and src_mod != target_mod:
                self.graph.add_edge(src_mod, target_mod, relation="IMPORTS")

        # 2. Arestas INHERITS entre classes
        for cls_id, base_name in self.pending_inherits:
            for target_id in self.name_to_node_ids.get(base_name, []):
                if self.graph.nodes[target_id]["kind"] == "class" and target_id != cls_id:
                    self.graph.add_edge(cls_id, target_id, relation="INHERITS")

        # 3. Arestas CALLS entre funcoes/metodos/classes
        for caller_id, callee_name in self.pending_calls:
            for target_id in self.name_to_node_ids.get(callee_name, []):
                if target_id != caller_id:
                    self.graph.add_edge(caller_id, target_id, relation="CALLS")


def traverse_multi_hop(
    graph: nx.DiGraph,
    seed_node_id: str,
    max_hops: int = 2,
) -> list[dict[str, str | int]]:
    """Executa travessia BFS direcionada a partir de um simbolo-semente ate max_hops."""
    if not graph.has_node(seed_node_id):
        raise KeyError(f"Nó semente não encontrado no grafo: {seed_node_id}")

    visited: set[str] = {seed_node_id}
    queue: deque[tuple[str, int, str]] = deque([(seed_node_id, 0, "SEED")])
    discovered: list[dict[str, str | int]] = []

    while queue:
        curr_id, hop, via_rel = queue.popleft()
        data = graph.nodes[curr_id]
        discovered.append(
            {
                "hop": hop,
                "via_relation": via_rel,
                "node_id": curr_id,
                "kind": data["kind"],
                "signature": data["signature"],
                "lines": f"{data['file_path']}:{data['start_line']}-{data['end_line']}",
            }
        )
        if hop >= max_hops:
            continue

        for _, neighbor_id, edge_attrs in graph.out_edges(curr_id, data=True):
            if neighbor_id not in visited:
                visited.add(neighbor_id)
                queue.append((neighbor_id, hop + 1, edge_attrs.get("relation", "RELATED")))

    return discovered


def export_graph_artifact(graph: nx.DiGraph, root_dir: Path, output_path: Path) -> CodeGraphArtifact:
    nodes = [CodeSymbolNode.model_validate(attrs) for _, attrs in graph.nodes(data=True)]
    edges = [
        CodeDependencyEdge(
            source=u,
            target=v,
            relation=attrs["relation"],
        )
        for u, v, attrs in graph.edges(data=True)
    ]
    artifact = CodeGraphArtifact(
        root_dir=str(root_dir),
        node_count=len(nodes),
        edge_count=len(edges),
        nodes=nodes,
        edges=edges,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return artifact


def main() -> None:
    codebase_dir = write_sample_codebase()
    builder = AstCodeGraphBuilder(codebase_dir)
    graph = builder.build()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = ARTIFACTS_DIR / "code_graph.json"
    artifact = export_graph_artifact(graph, codebase_dir, out_json)

    print(f"Codebase indexada: {codebase_dir}")
    print(f"Nós AST: {artifact.node_count} | Arestas de Dependência: {artifact.edge_count}")
    print(f"Artefato exportado: {out_json}\n" + "-" * 80)

    seed = "processor.py::PaymentOrchestrator.process_settlement"
    hops = traverse_multi_hop(graph, seed_node_id=seed, max_hops=2)
    print(f"Travessia Multi-Hop (2 hops) a partir de: {seed}")
    for item in hops:
        print(
            f"  [Hop {item['hop']} | {item['via_relation']:<14}] "
            f"{item['node_id']} ({item['lines']}) -> {item['signature']}"
        )


if __name__ == "__main__":
    main()
