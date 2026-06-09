"""Unit tests for the AST analyzer and intent inference."""

import tempfile
from pathlib import Path

from ast_analysis.analyzer import PythonASTAnalyzer


AUTH_CODE = '''
import jwt

def authenticate_user(token: str) -> dict:
    payload = jwt.decode(token, "secret", algorithms=["HS256"])
    return payload

def fetch_user_from_db(user_id: int):
    cursor = db.query("SELECT * FROM users WHERE id = ?", user_id)
    return cursor.fetchone()
'''


def test_functions_extracted():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "auth.py"
        p.write_text(AUTH_CODE)

        analyzer = PythonASTAnalyzer(Path(tmp))
        graph = analyzer.analyze()
        func_names = {info.name for info in graph.functions.values()}
        assert "authenticate_user" in func_names
        assert "fetch_user_from_db" in func_names


def test_undocumented_flagged():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "auth.py"
        p.write_text(AUTH_CODE)

        analyzer = PythonASTAnalyzer(Path(tmp))
        graph = analyzer.analyze()
        for func in graph.functions.values():
            assert not func.has_docstring  # none of these have docstrings


def test_intent_inference_auth():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "auth.py"
        p.write_text(AUTH_CODE)

        analyzer = PythonASTAnalyzer(Path(tmp))
        analyzer.analyze()

        key = next(
            k for k in analyzer.graph.functions
            if "authenticate_user" in k
        )
        intent = analyzer.infer_intent(key)
        assert intent["confidence"] in {"High", "Medium", "Low"}
        assert len(intent["signals"]) >= 1


def test_import_graph_built():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "auth.py"
        p.write_text(AUTH_CODE)

        analyzer = PythonASTAnalyzer(Path(tmp))
        graph = analyzer.analyze()
        assert graph.import_graph.number_of_nodes() >= 1
