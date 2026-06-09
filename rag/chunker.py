"""
Hierarchical chunker: splits a codebase into file, class, and function-level chunks.
Each chunk carries metadata for citation (file, line range, type).
"""

import ast
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str
    text: str
    file: str
    start_line: int
    end_line: int
    chunk_type: str   # "file" | "class" | "function"
    language: str
    name: str | None = None
    parent: str | None = None  # class name for method chunks


EXTENSION_TO_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".go": "go",
    ".rb": "ruby",
    ".php": "php",
}

MAX_TOKENS = {
    "file": 512,
    "class": 384,
    "function": 256,
}

# Rough token estimate: 1 token ≈ 4 characters
CHARS_PER_TOKEN = 4


def _token_len(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def _truncate(text: str, max_tokens: int) -> str:
    limit = max_tokens * CHARS_PER_TOKEN
    return text[:limit]


class HierarchicalChunker:
    def __init__(self, max_tokens: dict[str, int] | None = None):
        self.max_tokens = max_tokens or MAX_TOKENS

    def chunk_codebase(self, root: Path) -> list[Chunk]:
        chunks = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            lang = EXTENSION_TO_LANG.get(path.suffix.lower())
            if not lang:
                continue
            try:
                chunks.extend(self.chunk_file(path, lang))
            except Exception:
                pass
        return chunks

    def chunk_file(self, path: Path, language: str) -> list[Chunk]:
        source = path.read_text(errors="ignore")
        chunks = []
        rel = str(path)

        # File-level chunk (trimmed to max)
        file_text = _truncate(source, self.max_tokens["file"])
        chunks.append(Chunk(
            id=f"{rel}::file",
            text=file_text,
            file=rel,
            start_line=1,
            end_line=source.count("\n") + 1,
            chunk_type="file",
            language=language,
        ))

        if language == "python":
            chunks.extend(self._chunk_python(source, rel))
        else:
            chunks.extend(self._chunk_generic(source, rel, language))

        return chunks

    def _chunk_python(self, source: str, rel: str) -> list[Chunk]:
        chunks = []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []

        lines = source.splitlines()

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                body_text = "\n".join(lines[node.lineno - 1: node.end_lineno])
                chunks.append(Chunk(
                    id=f"{rel}::class::{node.name}",
                    text=_truncate(body_text, self.max_tokens["class"]),
                    file=rel,
                    start_line=node.lineno,
                    end_line=node.end_lineno,
                    chunk_type="class",
                    language="python",
                    name=node.name,
                ))
                for child in node.body:
                    if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                        method_text = "\n".join(lines[child.lineno - 1: child.end_lineno])
                        chunks.append(Chunk(
                            id=f"{rel}::method::{node.name}.{child.name}",
                            text=_truncate(method_text, self.max_tokens["function"]),
                            file=rel,
                            start_line=child.lineno,
                            end_line=child.end_lineno,
                            chunk_type="function",
                            language="python",
                            name=child.name,
                            parent=node.name,
                        ))

            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                # Top-level functions only (skip methods already captured above)
                if not any(
                    isinstance(parent, ast.ClassDef)
                    for parent in ast.walk(tree)
                    if hasattr(parent, "body") and node in getattr(parent, "body", [])
                ):
                    func_text = "\n".join(lines[node.lineno - 1: node.end_lineno])
                    chunks.append(Chunk(
                        id=f"{rel}::function::{node.name}",
                        text=_truncate(func_text, self.max_tokens["function"]),
                        file=rel,
                        start_line=node.lineno,
                        end_line=node.end_lineno,
                        chunk_type="function",
                        language="python",
                        name=node.name,
                    ))
        return chunks

    def _chunk_generic(self, source: str, rel: str, language: str) -> list[Chunk]:
        """Simple regex-based chunking for non-Python languages."""
        chunks = []
        lines = source.splitlines()

        # Match function-like patterns
        patterns = {
            "javascript": r"(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?\()",
            "java": r"(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\(",
            "go": r"func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)\s*\(",
            "typescript": r"(?:function\s+(\w+)|(?:const|let)\s+(\w+)\s*=\s*(?:async\s*)?\()",
        }
        pattern = patterns.get(language, r"(?:function|func|def)\s+(\w+)\s*\(")

        for m in re.finditer(pattern, source, re.MULTILINE):
            name = next((g for g in m.groups() if g), None)
            start_char = m.start()
            start_line = source[:start_char].count("\n") + 1
            # Grab up to 30 lines for the function body
            end_line = min(start_line + 30, len(lines))
            func_text = "\n".join(lines[start_line - 1: end_line])
            chunks.append(Chunk(
                id=f"{rel}::function::{name or start_line}",
                text=_truncate(func_text, self.max_tokens["function"]),
                file=rel,
                start_line=start_line,
                end_line=end_line,
                chunk_type="function",
                language=language,
                name=name,
            ))
        return chunks
