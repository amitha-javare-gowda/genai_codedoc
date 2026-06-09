"""Unit tests for the hierarchical chunker."""

import tempfile
from pathlib import Path

import pytest

from rag.chunker import HierarchicalChunker


SAMPLE_PYTHON = '''
class MyClass:
    """A simple class."""

    def method_one(self, x: int) -> str:
        """Do something."""
        return str(x)

    def method_two(self):
        pass


def top_level_func(a, b):
    return a + b
'''


def test_python_chunk_types():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "sample.py"
        p.write_text(SAMPLE_PYTHON)

        chunker = HierarchicalChunker()
        chunks = chunker.chunk_file(p, "python")

        types = {c.chunk_type for c in chunks}
        assert "file" in types
        assert "class" in types
        assert "function" in types


def test_file_chunk_present():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "sample.py"
        p.write_text(SAMPLE_PYTHON)

        chunker = HierarchicalChunker()
        chunks = chunker.chunk_file(p, "python")
        file_chunks = [c for c in chunks if c.chunk_type == "file"]
        assert len(file_chunks) == 1


def test_function_names_captured():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "sample.py"
        p.write_text(SAMPLE_PYTHON)

        chunker = HierarchicalChunker()
        chunks = chunker.chunk_file(p, "python")
        func_names = {c.name for c in chunks if c.chunk_type == "function"}
        assert "top_level_func" in func_names or "method_one" in func_names


def test_truncation():
    long_code = "x = 1\n" * 5000
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "big.py"
        p.write_text(long_code)

        chunker = HierarchicalChunker()
        chunks = chunker.chunk_file(p, "python")
        file_chunks = [c for c in chunks if c.chunk_type == "file"]
        max_chars = chunker.max_tokens["file"] * 4
        assert len(file_chunks[0].text) <= max_chars + 10  # small tolerance
