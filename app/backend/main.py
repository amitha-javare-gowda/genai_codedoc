"""
FastAPI backend for CodeDoc AI.
Endpoints:
  POST /upload        — upload a ZIP or GitHub URL, build the vector store
  POST /docstring     — generate a docstring for a code snippet
  POST /onboarding    — generate an onboarding guide for the loaded codebase
  POST /qa            — ask a question grounded in the loaded codebase
  GET  /status        — vector store status
  GET  /graph         — AST analysis graph summary
"""

import io
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import git
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel

from app.backend.generator import CodeDocGenerator
from ast_analysis.analyzer import PythonASTAnalyzer
from rag.chunker import HierarchicalChunker
from rag.embedder import VectorStore
from rag.retriever import Retriever

app = FastAPI(title="CodeDoc AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_cfg = yaml.safe_load(open("configs/config.yaml"))

# ── Singleton state ─────────────────────────────────────────────────────────
_generator = CodeDocGenerator()
_vector_store: VectorStore | None = None
_retriever: Retriever | None = None
_ast_analyzer: PythonASTAnalyzer | None = None
_codebase_root: Path | None = None
_upload_dir = Path(tempfile.gettempdir()) / "codedoc_uploads"
_upload_dir.mkdir(exist_ok=True)


# ── Request / Response Models ────────────────────────────────────────────────

class DocstringRequest(BaseModel):
    code: str
    language: str = "python"


class OnboardingRequest(BaseModel):
    use_ast: bool = True


class QARequest(BaseModel):
    question: str


class UploadURLRequest(BaseModel):
    github_url: str


# ── Helpers ──────────────────────────────────────────────────────────────────

def _build_index(root: Path):
    global _vector_store, _retriever, _ast_analyzer, _codebase_root
    _codebase_root = root

    chunker = HierarchicalChunker()
    chunks = chunker.chunk_codebase(root)
    logger.info(f"Created {len(chunks)} chunks from codebase.")

    backend = _cfg["rag"]["vector_store"]
    vs_dir = str(_upload_dir / "vectorstore")
    _vector_store = VectorStore(backend=backend, persist_dir=vs_dir)
    _vector_store.build(chunks)

    _retriever = Retriever(_vector_store)

    _ast_analyzer = PythonASTAnalyzer(root)
    _ast_analyzer.analyze()


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/status")
def status():
    return {
        "vector_store_ready": _vector_store is not None,
        "codebase_path": str(_codebase_root) if _codebase_root else None,
    }


@app.post("/upload/zip")
async def upload_zip(file: UploadFile = File(...)):
    if not file.filename.endswith(".zip"):
        raise HTTPException(400, "Only .zip files are accepted")

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    max_mb = _cfg["app"]["max_upload_size_mb"]
    if size_mb > max_mb:
        raise HTTPException(413, f"File too large ({size_mb:.1f} MB > {max_mb} MB)")

    extract_dir = _upload_dir / "codebase"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir()

    with zipfile.ZipFile(io.BytesIO(contents)) as zf:
        zf.extractall(extract_dir)

    # If zip has a single top-level dir, descend into it
    children = list(extract_dir.iterdir())
    root = children[0] if len(children) == 1 and children[0].is_dir() else extract_dir

    _build_index(root)
    return {"message": "Codebase indexed.", "root": str(root)}


@app.post("/upload/github")
def upload_github(req: UploadURLRequest):
    clone_dir = _upload_dir / "codebase"
    if clone_dir.exists():
        shutil.rmtree(clone_dir)
    try:
        logger.info(f"Cloning {req.github_url} ...")
        git.Repo.clone_from(req.github_url, clone_dir, depth=1, timeout=120)
    except Exception as e:
        raise HTTPException(400, f"Failed to clone repo: {e}")

    _build_index(clone_dir)
    return {"message": "Repository cloned and indexed.", "url": req.github_url}


@app.post("/docstring")
def docstring(req: DocstringRequest):
    result = _generator.generate_docstring(req.code, req.language)

    # Augment with AST intent if analyzer is ready and it's Python
    if _ast_analyzer and req.language == "python":
        # Best-effort: try to find a matching function in the graph
        for key, func in _ast_analyzer.graph.functions.items():
            if not func.has_docstring and req.code[:100] in open(func.file, errors="ignore").read():
                intent = _ast_analyzer.infer_intent(key)
                result["ast_intent"] = intent
                break

    return result


@app.post("/onboarding")
def onboarding(req: OnboardingRequest):
    if _codebase_root is None:
        raise HTTPException(400, "No codebase loaded. Upload first.")

    if req.use_ast and _ast_analyzer:
        repo_summary = _ast_analyzer.graph.to_summary()
        # Append top undocumented functions as extra context
        undoc = [
            f"{k} ({v.file}:{v.lineno})"
            for k, v in list(_ast_analyzer.graph.functions.items())[:20]
            if not v.has_docstring
        ]
        if undoc:
            repo_summary += "\n\nUndocumented functions:\n" + "\n".join(undoc)
    else:
        # Fall back to directory listing
        files = [str(p.relative_to(_codebase_root)) for p in _codebase_root.rglob("*") if p.is_file()]
        repo_summary = "Files:\n" + "\n".join(files[:100])

    result = _generator.generate_onboarding(repo_summary)
    return result


@app.post("/qa")
def qa(req: QARequest):
    if _retriever is None:
        raise HTTPException(400, "No codebase loaded. Upload first.")

    retrieved = _retriever.retrieve(req.question)
    if not retrieved:
        return {
            "answer": "I could not find relevant code for your question.",
            "citations": [],
            "confidence": "Low",
            "confidence_score": 0.0,
            "confidence_explanation": "No matching code chunks found in the indexed codebase.",
        }

    context = _retriever.format_context(retrieved)
    citations = [r.citation for r in retrieved]
    result = _generator.answer_question(req.question, context, citations)
    return result


@app.get("/graph")
def graph():
    if _ast_analyzer is None:
        raise HTTPException(400, "No codebase analyzed yet.")
    g = _ast_analyzer.graph
    return {
        "num_files": len(g.file_modules),
        "num_functions": len(g.functions),
        "num_classes": len(g.classes),
        "undocumented_count": sum(1 for f in g.functions.values() if not f.has_docstring),
        "summary": g.to_summary(),
        "top_undocumented": [
            {
                "key": k,
                "file": v.file,
                "line": v.lineno,
                "intent": _ast_analyzer.infer_intent(k),
            }
            for k, v in list(g.functions.items())[:10]
            if not v.has_docstring
        ],
    }


if __name__ == "__main__":
    import uvicorn
    host = _cfg["app"]["host"]
    port = _cfg["app"]["port"]
    uvicorn.run("app.backend.main:app", host=host, port=port, reload=True)
