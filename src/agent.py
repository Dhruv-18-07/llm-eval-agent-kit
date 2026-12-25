"""Lightweight RAG + tool-calling agent harness with BM25/TF-IDF retrieval and trace logging."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.providers import BaseLLMProvider, OfflineProvider

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "should",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

_SAFE_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

def _safe_round(value: float, ndigits: float | None = None) -> float:
    if ndigits is None:
        return float(round(value))
    if not float(ndigits).is_integer():
        raise ValueError("round() ndigits argument must be an integer.")
    return float(round(value, int(ndigits)))


_SAFE_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": _safe_round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that filters common English stopwords."""
    raw = re.findall(r"[a-z0-9_]+", text.lower())
    return [tok for tok in raw if tok not in STOPWORDS and len(tok) > 1]


@dataclass
class KBDocument:
    """Knowledge-base document indexed by the local retriever."""

    doc_id: str
    title: str
    content: str
    tags: list[str] = field(default_factory=list)


@dataclass
class RetrievedChunk:
    """Scored retrieval hit returned by LocalRetriever."""

    doc_id: str
    title: str
    content: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "content": self.content,
            "score": round(self.score, 4),
        }


@dataclass
class ToolSpec:
    """Registered tool metadata and callable handler."""

    name: str
    description: str
    handler: Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class AgentStep:
    """Single audited step recorded in an agent execution trace."""

    step_index: int
    action: str
    input_data: dict[str, Any]
    output_data: dict[str, Any]
    latency_ms: float
    status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "action": self.action,
            "input": self.input_data,
            "output": self.output_data,
            "latency_ms": round(self.latency_ms, 3),
            "status": self.status,
        }


@dataclass
class AgentResult:
    """Structured output returned from a single RAG + tool-calling agent run."""

    query: str
    answer: str
    citations: list[str]
    retrieved_docs: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    steps: list[AgentStep]
    total_latency_ms: float
    provider: str
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": list(self.citations),
            "retrieved_docs": list(self.retrieved_docs),
            "tool_calls": list(self.tool_calls),
            "steps": [step.to_dict() for step in self.steps],
            "total_latency_ms": round(self.total_latency_ms, 3),
            "provider": self.provider,
            "model": self.model,
        }


def load_knowledge_base(kb_path: str | Path) -> tuple[list[KBDocument], dict[str, dict[str, Any]]]:
    """Load documents and structured lookup entries from a JSON knowledge base file."""
    path = Path(kb_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if isinstance(raw, list):
        doc_items = raw
        lookup_table: dict[str, dict[str, Any]] = {}
    elif isinstance(raw, dict):
        doc_items = raw.get("documents", [])
        lookup_table = raw.get("lookup_table", {})
    else:
        raise ValueError("Knowledge base JSON must be an object or list of documents.")

    documents = [
        KBDocument(
            doc_id=str(item["doc_id"]),
            title=str(item["title"]),
            content=str(item["content"]),
            tags=[str(t) for t in item.get("tags", [])],
        )
        for item in doc_items
    ]
    return documents, lookup_table


class LocalRetriever:
    """Pure-Python lexical retriever supporting Okapi BM25 and TF-IDF cosine similarity."""

    def __init__(
        self,
        documents: list[KBDocument],
        mode: str = "bm25",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        normalized_mode = mode.strip().lower()
        if normalized_mode not in {"bm25", "tfidf"}:
            raise ValueError("Retrieval mode must be 'bm25' or 'tfidf'.")

        self.documents = list(documents)
        self.mode = normalized_mode
        self.k1 = k1
        self.b = b

        self._doc_tokens: list[list[str]] = []
        self._doc_tfs: list[Counter[str]] = []
        self._df: Counter[str] = Counter()

        for doc in self.documents:
            combined = f"{doc.title} {' '.join(doc.tags)} {doc.content}"
            tokens = tokenize(combined)
            self._doc_tokens.append(tokens)
            tf = Counter(tokens)
            self._doc_tfs.append(tf)
            for term in tf:
                self._df[term] += 1

        self._num_docs = len(self.documents)
        self._avg_dl = (
            sum(len(tokens) for tokens in self._doc_tokens) / self._num_docs
            if self._num_docs
            else 0.0
        )

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.01) -> list[RetrievedChunk]:
        """Rank documents for a query and return up to top_k hits above min_score."""
        if not self.documents or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[float, KBDocument]] = []
        for idx, doc in enumerate(self.documents):
            if self.mode == "bm25":
                score = self._score_bm25(query_tokens, idx)
            else:
                score = self._score_tfidf(query_tokens, idx)
            if score >= min_score:
                scored.append((score, doc))

        scored.sort(key=lambda item: (-item[0], item[1].doc_id))
        return [
            RetrievedChunk(
                doc_id=doc.doc_id,
                title=doc.title,
                content=doc.content,
                score=score,
            )
            for score, doc in scored[:top_k]
        ]

    def _score_bm25(self, query_tokens: list[str], doc_idx: int) -> float:
        tf_map = self._doc_tfs[doc_idx]
        doc_len = len(self._doc_tokens[doc_idx])
        if doc_len == 0 or self._avg_dl == 0:
            return 0.0

        score = 0.0
        for term in set(query_tokens):
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = self._df[term]
            idf = math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_dl))
            score += idf * ((tf * (self.k1 + 1.0)) / denom)
        return score

    def _score_tfidf(self, query_tokens: list[str], doc_idx: int) -> float:
        doc_tf = self._doc_tfs[doc_idx]
        if not doc_tf:
            return 0.0

        query_tf = Counter(query_tokens)

        def idf(term: str) -> float:
            return math.log((1.0 + self._num_docs) / (1.0 + self._df.get(term, 0))) + 1.0

        doc_weights = {term: count * idf(term) for term, count in doc_tf.items()}
        query_weights = {term: count * idf(term) for term, count in query_tf.items()}

        dot = sum(
            weight * doc_weights.get(term, 0.0)
            for term, weight in query_weights.items()
        )
        if dot <= 0.0:
            return 0.0

        doc_norm = math.sqrt(sum(w * w for w in doc_weights.values()))
        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
        if doc_norm == 0.0 or query_norm == 0.0:
            return 0.0
        return dot / (doc_norm * query_norm)


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are permitted.")
        return float(node.value)
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_BINARY_OPS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if op_type is ast.Pow and (abs(right) > 1000 or abs(left) > 1e6):
            raise ValueError("Exponentiation bounds exceeded.")
        if op_type in {ast.Div, ast.FloorDiv, ast.Mod} and right == 0:
            raise ZeroDivisionError("Division by zero.")
        return float(_SAFE_BINARY_OPS[op_type](left, right))
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _SAFE_UNARY_OPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return float(_SAFE_UNARY_OPS[op_type](_eval_ast_node(node.operand)))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS:
            raise ValueError("Only whitelisted math functions are permitted.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calculator calls.")
        args = [_eval_ast_node(arg) for arg in node.args]
        return float(_SAFE_FUNCTIONS[node.func.id](*args))
    raise ValueError(f"Disallowed AST expression node: {type(node).__name__}")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a numeric arithmetic expression via an AST whitelist."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Expression must not be empty.")
    if len(cleaned) > 200:
        raise ValueError("Expression exceeds maximum allowed length of 200 characters.")

    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid arithmetic syntax: {exc.msg}") from exc

    value = _eval_ast_node(parsed)
    if math.isnan(value) or math.isinf(value):
        raise ValueError("Result is not a finite number.")

    if value.is_integer():
        formatted = str(int(value))
    else:
        formatted = f"{value:.6f}".rstrip("0").rstrip(".")

    return {
        "expression": cleaned,
        "value": value,
        "formatted": formatted,
    }


class ToolRegistry:
    """Explicit registry for safe tool discovery, validation, and timed execution."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self) -> list[dict[str, str]]:
        return [
            {"name": spec.name, "description": spec.description}
            for spec in sorted(self._tools.values(), key=lambda s: s.name)
        ]

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        if name not in self._tools:
            return {
                "tool": name,
                "args": args,
                "status": "error",
                "output": None,
                "error": f"Unknown tool '{name}'.",
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            }

        try:
            output = self._tools[name].handler(args)
            return {
                "tool": name,
                "args": args,
                "status": "ok",
                "output": output,
                "error": None,
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "tool": name,
                "args": args,
                "status": "error",
                "output": None,
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            }


def build_default_tool_registry(
    lookup_table: dict[str, dict[str, Any]] | None = None,
) -> ToolRegistry:
    """Create the default safe tool registry containing calculator and kv_lookup."""
    table = {k.lower(): v for k, v in (lookup_table or {}).items()}
    registry = ToolRegistry()

    def _calc_handler(args: dict[str, Any]) -> dict[str, Any]:
        expr = str(args.get("expression", ""))
        return safe_calculate(expr)

    def _lookup_handler(args: dict[str, Any]) -> dict[str, Any]:
        raw_key = str(args.get("key", "")).strip()
        normalized = raw_key.lower().replace(" ", "_")
        if not normalized:
            raise ValueError("Lookup key must not be empty.")
        if normalized in table:
            return {"key": normalized, "entry": table[normalized]}
        matches = [k for k in table if normalized in k or k in normalized]
        if len(matches) == 1:
            matched_key = matches[0]
            return {"key": matched_key, "entry": table[matched_key]}
        raise KeyError(f"Key '{raw_key}' was not found in the lookup table.")

    registry.register(
        ToolSpec(
            name="calculator",
            description="Safely evaluates arithmetic expressions using an AST whitelist.",
            handler=_calc_handler,
        )
    )
    registry.register(
        ToolSpec(
            name="kv_lookup",
            description="Looks up operational metrics, SLAs, and policy thresholds by key.",
            handler=_lookup_handler,
        )
    )
    return registry


class RAGToolAgent:
    """Lightweight retrieval-augmented and tool-calling agent with step trace logging."""

    def __init__(
        self,
        documents: list[KBDocument],
        lookup_table: dict[str, dict[str, Any]] | None = None,
        provider: BaseLLMProvider | None = None,
        retrieval_mode: str = "bm25",
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self.documents = documents
        self.lookup_table = {k.lower(): v for k, v in (lookup_table or {}).items()}
        self.provider = provider or OfflineProvider()
        self.retriever = LocalRetriever(documents=documents, mode=retrieval_mode)
        self.tool_registry = tool_registry or build_default_tool_registry(self.lookup_table)

    @classmethod
    def from_kb_file(
        cls,
        kb_path: str | Path,
        provider: BaseLLMProvider | None = None,
        retrieval_mode: str = "bm25",
    ) -> "RAGToolAgent":
        documents, lookup_table = load_knowledge_base(kb_path)
        return cls(
            documents=documents,
            lookup_table=lookup_table,
            provider=provider,
            retrieval_mode=retrieval_mode,
        )

    def _plan_tool_calls(self, query: str) -> list[tuple[str, dict[str, Any]]]:
        planned: list[tuple[str, dict[str, Any]]] = []
        lowered = query.lower()

        # 1. Explicit key lookup trigger ("look up <key>", "lookup <key>", or exact key mention)
        lookup_match = re.search(
            r"\b(?:look\s+up|lookup)\s+(?:the\s+)?([a-z0-9_]+)",
            lowered,
        )
        if lookup_match:
            planned.append(("kv_lookup", {"key": lookup_match.group(1)}))
            return planned

        for key in self.lookup_table:
            if key in lowered:
                planned.append(("kv_lookup", {"key": key}))
                return planned

        # 2. Arithmetic expression detection
        expr = self._extract_math_expression(query)
        if expr is not None:
            planned.append(("calculator", {"expression": expr}))

        return planned

    @staticmethod
    def _extract_math_expression(query: str) -> str | None:
        # Prefer expression following a colon when math keywords are present.
        if ":" in query and re.search(
            r"\b(calculate|compute|evaluate|math|ratio|score|cost|percentage|sum|divide|multiply)\b",
            query,
            flags=re.IGNORECASE,
        ):
            candidate = query.split(":", 1)[1].strip().rstrip("?.")
            if re.search(r"\d", candidate) and re.search(r"[+\-*/%]", candidate):
                return candidate

        # Fallback: standalone arithmetic expression anywhere in the query.
        match = re.search(
            r"([(\s]*(?:\b(?:sqrt|abs|round|min|max)\s*\()?\s*-?\d+(?:\.\d+)?(?:\s*[+\-*/%]+\s*[(\s]*-?\d+(?:\.\d+)?[)\s]*)+)",
            query,
        )
        if match:
            candidate = match.group(1).strip().rstrip("?.")
            if re.search(r"[+\-*/%]", candidate):
                return candidate
        return None

    def run(
        self,
        query: str,
        top_k: int = 3,
        seed: int | None = None,
    ) -> AgentResult:
        """Execute retrieve -> plan/call tools -> synthesize with full trace logging."""
        run_start = time.perf_counter()
        steps: list[AgentStep] = []
        step_idx = 1

        # Step 1: Plan & execute tools if applicable.
        planned_tools = self._plan_tool_calls(query)
        tool_calls: list[dict[str, Any]] = []
        for tool_name, tool_args in planned_tools:
            call_result = self.tool_registry.execute(tool_name, tool_args)
            tool_calls.append(call_result)
            steps.append(
                AgentStep(
                    step_index=step_idx,
                    action=f"tool:{tool_name}",
                    input_data=tool_args,
                    output_data={
                        "output": call_result["output"],
                        "error": call_result["error"],
                    },
                    latency_ms=call_result["latency_ms"],
                    status=call_result["status"],
                )
            )
            step_idx += 1

        # Step 2: Retrieve relevant local KB passages.
        ret_start = time.perf_counter()
        chunks = self.retriever.retrieve(query, top_k=top_k)
        ret_latency_ms = (time.perf_counter() - ret_start) * 1000.0
        retrieved_dicts = [chunk.to_dict() for chunk in chunks]
        steps.append(
            AgentStep(
                step_index=step_idx,
                action=f"retrieve:{self.retriever.mode}",
                input_data={"query": query, "top_k": top_k},
                output_data={
                    "hit_count": len(retrieved_dicts),
                    "doc_ids": [d["doc_id"] for d in retrieved_dicts],
                },
                latency_ms=ret_latency_ms,
                status="ok",
            )
        )
        step_idx += 1

        # Step 3: Synthesize grounded response via provider.
        synth_response = self.provider.synthesize_grounded_answer(
            query=query,
            retrieved_docs=retrieved_dicts,
            tool_outputs=tool_calls,
            seed=seed,
        )
        citations = sorted(set(re.findall(r"\[(doc_[a-z0-9_]+)\]", synth_response.text)))
        steps.append(
            AgentStep(
                step_index=step_idx,
                action="synthesize",
                input_data={
                    "provider": synth_response.provider,
                    "model": synth_response.model,
                    "context_docs": len(retrieved_dicts),
                    "tool_outputs": len(tool_calls),
                },
                output_data={
                    "citations": citations,
                    "usage": synth_response.usage,
                },
                latency_ms=synth_response.latency_ms,
                status="ok",
            )
        )

        total_latency_ms = (time.perf_counter() - run_start) * 1000.0
        return AgentResult(
            query=query,
            answer=synth_response.text,
            citations=citations,
            retrieved_docs=retrieved_dicts,
            tool_calls=tool_calls,
            steps=steps,
            total_latency_ms=round(total_latency_ms, 3),
            provider=synth_response.provider,
            model=synth_response.model,
        )
