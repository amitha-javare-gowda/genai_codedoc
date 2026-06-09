"""
AST-based static analysis layer.
Parses call graphs, import graphs, and class hierarchies from a codebase
to infer intent when documentation is sparse.
"""

import ast
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
from loguru import logger


@dataclass
class FunctionInfo:
    name: str
    file: str
    lineno: int
    decorators: list[str]
    calls: list[str]
    imports_used: list[str]
    has_docstring: bool
    signature: str


@dataclass
class ClassInfo:
    name: str
    file: str
    lineno: int
    bases: list[str]
    methods: list[str]
    has_docstring: bool


@dataclass
class CodebaseGraph:
    call_graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    import_graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    functions: dict[str, FunctionInfo] = field(default_factory=dict)
    classes: dict[str, ClassInfo] = field(default_factory=dict)
    file_modules: dict[str, str] = field(default_factory=dict)  # path -> module name

    def to_summary(self) -> str:
        lines = [
            f"Files analyzed: {len(self.file_modules)}",
            f"Functions found: {len(self.functions)}",
            f"Classes found: {len(self.classes)}",
            f"Undocumented functions: {sum(1 for f in self.functions.values() if not f.has_docstring)}",
        ]
        # Top-level entry points (no callers)
        entry_points = [
            n for n in self.call_graph.nodes
            if self.call_graph.in_degree(n) == 0 and n in self.functions
        ]
        if entry_points:
            lines.append(f"Likely entry points: {', '.join(entry_points[:5])}")

        # Most-called functions
        if self.call_graph.nodes:
            top_called = sorted(
                self.call_graph.nodes,
                key=lambda n: self.call_graph.in_degree(n),
                reverse=True,
            )[:5]
            lines.append(f"Most-called functions: {', '.join(top_called)}")

        return "\n".join(lines)


class PythonASTAnalyzer:
    def __init__(self, root: Path):
        self.root = root
        self.graph = CodebaseGraph()

    def analyze(self) -> CodebaseGraph:
        py_files = list(self.root.rglob("*.py"))
        logger.info(f"Analyzing {len(py_files)} Python files ...")
        for f in py_files:
            self._analyze_file(f)
        self._build_call_graph()
        return self.graph

    def _module_name(self, path: Path) -> str:
        try:
            rel = path.relative_to(self.root)
            return str(rel).replace(os.sep, ".").removesuffix(".py")
        except ValueError:
            return path.stem

    def _analyze_file(self, path: Path):
        try:
            source = path.read_text(errors="ignore")
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            return

        module = self._module_name(path)
        self.graph.file_modules[str(path)] = module
        self.graph.import_graph.add_node(module)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.graph.import_graph.add_edge(module, alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.graph.import_graph.add_edge(module, node.module)
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                self._extract_function(node, path, module)
            elif isinstance(node, ast.ClassDef):
                self._extract_class(node, path)

    def _extract_function(self, node: ast.FunctionDef, path: Path, module: str):
        key = f"{module}.{node.name}"
        has_doc = (
            isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ) if node.body else False

        calls = []
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    calls.append(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    calls.append(child.func.attr)

        decorators = []
        for d in node.decorator_list:
            if isinstance(d, ast.Name):
                decorators.append(d.id)
            elif isinstance(d, ast.Attribute):
                decorators.append(d.attr)

        try:
            sig = ast.unparse(node.args)
        except Exception:
            sig = ""

        self.graph.functions[key] = FunctionInfo(
            name=node.name,
            file=str(path),
            lineno=node.lineno,
            decorators=decorators,
            calls=calls,
            imports_used=[],
            has_docstring=has_doc,
            signature=sig,
        )

    def _extract_class(self, node: ast.ClassDef, path: Path):
        module = self.graph.file_modules.get(str(path), path.stem)
        key = f"{module}.{node.name}"
        has_doc = (
            isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        ) if node.body else False

        methods = [
            n.name for n in ast.walk(node)
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
        ]
        bases = [ast.unparse(b) for b in node.bases]

        self.graph.classes[key] = ClassInfo(
            name=node.name,
            file=str(path),
            lineno=node.lineno,
            bases=bases,
            methods=methods,
            has_docstring=has_doc,
        )

    def _build_call_graph(self):
        for func_key, func_info in self.graph.functions.items():
            self.graph.call_graph.add_node(func_key)
            for called in func_info.calls:
                # Try to resolve to a known function
                matches = [k for k in self.graph.functions if k.endswith(f".{called}")]
                if matches:
                    for m in matches:
                        self.graph.call_graph.add_edge(func_key, m)
                else:
                    self.graph.call_graph.add_edge(func_key, called)

    def infer_intent(self, func_key: str) -> dict:
        """
        Infer the likely purpose of an undocumented function from static signals.
        Returns intent string and confidence signals.
        """
        func = self.graph.functions.get(func_key)
        if not func:
            return {"intent": "unknown", "signals": [], "confidence": "Low"}

        signals = []
        intent_parts = []

        name_lower = func.name.lower()
        if any(kw in name_lower for kw in ["auth", "login", "token", "jwt", "session"]):
            signals.append("name suggests authentication")
            intent_parts.append("authentication")
        if any(kw in name_lower for kw in ["parse", "decode", "encode", "serialize"]):
            signals.append("name suggests data transformation")
            intent_parts.append("data parsing/serialization")
        if any(kw in name_lower for kw in ["fetch", "get", "query", "retrieve", "load"]):
            signals.append("name suggests data retrieval")
            intent_parts.append("data retrieval")
        if any(kw in name_lower for kw in ["save", "write", "store", "persist", "upload"]):
            signals.append("name suggests data persistence")
            intent_parts.append("data persistence")
        if any(kw in name_lower for kw in ["validate", "check", "verify", "assert"]):
            signals.append("name suggests validation")
            intent_parts.append("input validation")

        for call in func.calls:
            call_lower = call.lower()
            if "jwt" in call_lower or "token" in call_lower:
                signals.append("calls JWT/token functions")
            if "db" in call_lower or "query" in call_lower or "cursor" in call_lower:
                signals.append("calls database functions")
            if "request" in call_lower or "response" in call_lower or "http" in call_lower:
                signals.append("calls HTTP/request functions")

        for dec in func.decorators:
            if "route" in dec or "app" in dec:
                signals.append(f"decorated with @{dec} (likely HTTP endpoint)")
                intent_parts.append("HTTP endpoint handler")
            if "cache" in dec:
                signals.append(f"decorated with @{dec} (result is cached)")

        callers = list(self.graph.call_graph.predecessors(func_key))
        if not callers:
            signals.append("no callers found (likely an entry point or utility)")

        intent = ", ".join(intent_parts) if intent_parts else "general purpose utility"
        num_signals = len(signals)
        confidence = "High" if num_signals >= 3 else "Medium" if num_signals >= 1 else "Low"

        return {
            "intent": intent,
            "signals": signals,
            "confidence": confidence,
            "callers": callers[:5],
            "callees": list(self.graph.call_graph.successors(func_key))[:5],
        }

    def export_graph(self, out_path: Path):
        data = {
            "functions": [
                {
                    "key": k,
                    "name": v.name,
                    "file": v.file,
                    "lineno": v.lineno,
                    "has_docstring": v.has_docstring,
                    "intent": self.infer_intent(k),
                }
                for k, v in self.graph.functions.items()
            ],
            "classes": [
                {"key": k, "name": v.name, "file": v.file, "bases": v.bases}
                for k, v in self.graph.classes.items()
            ],
        }
        out_path.write_text(json.dumps(data, indent=2))
        logger.info(f"Graph exported to {out_path}")
