"""
CodeDoc AI — Streamlit Web Interface
Run:  streamlit run app/frontend/streamlit_app.py
"""

import io
import json
import time

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="CodeDoc AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.confidence-high   { background:#d4edda; color:#155724; padding:4px 10px; border-radius:12px; font-weight:600; }
.confidence-medium { background:#fff3cd; color:#856404; padding:4px 10px; border-radius:12px; font-weight:600; }
.confidence-low    { background:#f8d7da; color:#721c24; padding:4px 10px; border-radius:12px; font-weight:600; }
.citation-chip { background:#e9ecef; padding:2px 8px; border-radius:10px; font-size:0.85em; margin:2px; display:inline-block; }
.section-header { font-size:1.1rem; font-weight:600; margin-bottom:0.5rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def api(method: str, path: str, **kwargs):
    try:
        resp = getattr(requests, method)(f"{API_BASE}{path}", timeout=120, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the backend. Start it with: `python app/backend/main.py`")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def confidence_badge(level: str) -> str:
    cls = f"confidence-{level.lower()}"
    return f'<span class="{cls}">{level}</span>'


def citations_html(citations: list[str]) -> str:
    chips = "".join(f'<span class="citation-chip">📄 {c}</span>' for c in citations)
    return f"<div style='margin-top:6px'>{chips}</div>"


# ── Sidebar: Codebase Upload ──────────────────────────────────────────────────
with st.sidebar:
    st.image("https://placehold.co/240x60/1e1e2e/cdd6f4?text=CodeDoc+AI", use_column_width=True)
    st.markdown("---")
    st.subheader("Load Codebase")

    upload_mode = st.radio("Source", ["ZIP Upload", "GitHub URL"], horizontal=True)

    if upload_mode == "ZIP Upload":
        uploaded = st.file_uploader("Upload codebase ZIP", type=["zip"])
        if uploaded and st.button("Index Codebase", type="primary"):
            with st.spinner("Uploading & indexing..."):
                result = api("post", "/upload/zip", files={"file": (uploaded.name, uploaded.getvalue(), "application/zip")})
            if result:
                st.success(result.get("message", "Indexed!"))
                st.session_state["indexed"] = True
    else:
        gh_url = st.text_input("GitHub URL", placeholder="https://github.com/user/repo")
        if st.button("Clone & Index", type="primary"):
            with st.spinner("Cloning & indexing..."):
                result = api("post", "/upload/github", json={"github_url": gh_url})
            if result:
                st.success(result.get("message", "Done!"))
                st.session_state["indexed"] = True

    st.markdown("---")
    status = api("get", "/status")
    if status:
        icon = "🟢" if status.get("vector_store_ready") else "🔴"
        st.caption(f"{icon} Vector store: {'ready' if status.get('vector_store_ready') else 'not loaded'}")
        if status.get("codebase_path"):
            st.caption(f"📁 `{status['codebase_path'].split('/')[-1]}`")


# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab_qa, tab_doc, tab_onboard, tab_graph = st.tabs([
    "💬 Q&A",
    "📝 Generate Docstring",
    "📖 Onboarding Guide",
    "🔍 Code Graph",
])


# ── Tab 1: Q&A ────────────────────────────────────────────────────────────────
with tab_qa:
    st.markdown("### Ask a question about your codebase")
    st.caption("Answers are grounded in retrieved code with file + line citations.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)

    question = st.chat_input("e.g. Where is user authentication handled?")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving & generating..."):
                result = api("post", "/qa", json={"question": question})

            if result:
                answer = result.get("answer", "")
                citations = result.get("citations", [])
                conf = result.get("confidence", "Low")
                conf_score = result.get("confidence_score", 0)
                conf_exp = result.get("confidence_explanation", "")

                content = f"{answer}\n\n"
                st.markdown(answer)
                st.markdown(
                    f"**Confidence:** {confidence_badge(conf)} &nbsp; `{conf_score:.0%}`",
                    unsafe_allow_html=True,
                )
                if conf_exp:
                    st.caption(f"*{conf_exp}*")
                if citations:
                    st.markdown("**Sources:**", unsafe_allow_html=True)
                    st.markdown(citations_html(citations), unsafe_allow_html=True)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"{answer}\n\n**Confidence:** {conf} ({conf_score:.0%})\n\nSources: {', '.join(citations)}",
                })
            else:
                st.warning("No answer returned.")

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()


# ── Tab 2: Docstring Generator ────────────────────────────────────────────────
with tab_doc:
    st.markdown("### Generate Docstring")
    col1, col2 = st.columns([3, 2])

    with col1:
        lang = st.selectbox("Language", ["python", "javascript", "java", "go", "ruby", "php"])
        code_input = st.text_area(
            "Paste your function here",
            height=280,
            placeholder="def my_function(x, y):\n    ...",
        )
        generate_btn = st.button("Generate Docstring", type="primary")

    with col2:
        if generate_btn and code_input.strip():
            with st.spinner("Generating..."):
                result = api("post", "/docstring", json={"code": code_input, "language": lang})
            if result:
                st.markdown("**Generated Docstring:**")
                docstring = result.get("docstring", "")
                st.code(docstring, language="text")

                conf = result.get("confidence", "Low")
                conf_score = result.get("confidence_score", 0)
                conf_exp = result.get("confidence_explanation", "")
                st.markdown(
                    f"**Confidence:** {confidence_badge(conf)} &nbsp; `{conf_score:.0%}`",
                    unsafe_allow_html=True,
                )
                st.caption(f"*{conf_exp}*")

                if result.get("ast_intent"):
                    intent = result["ast_intent"]
                    st.markdown("**AST-Inferred Intent:**")
                    st.info(f"{intent.get('intent', 'N/A')} — signals: {', '.join(intent.get('signals', []))}")

                st.download_button(
                    "Download docstring",
                    data=docstring,
                    file_name="docstring.txt",
                    mime="text/plain",
                )
        elif generate_btn:
            st.warning("Paste some code first.")


# ── Tab 3: Onboarding Guide ───────────────────────────────────────────────────
with tab_onboard:
    st.markdown("### Generate Onboarding Guide")
    st.caption("Produces a structured guide from your indexed codebase.")

    use_ast = st.toggle("Use AST analysis for richer context", value=True)
    if st.button("Generate Guide", type="primary"):
        if not st.session_state.get("indexed"):
            st.warning("Load a codebase first (sidebar).")
        else:
            with st.spinner("Generating onboarding guide... this may take ~30s"):
                result = api("post", "/onboarding", json={"use_ast": use_ast})
            if result:
                guide = result.get("guide", "")
                st.markdown(guide)
                st.download_button(
                    "Download as Markdown",
                    data=guide,
                    file_name="onboarding_guide.md",
                    mime="text/markdown",
                )


# ── Tab 4: Code Graph ─────────────────────────────────────────────────────────
with tab_graph:
    st.markdown("### AST Code Graph")
    st.caption("Static analysis of your codebase: call graphs, class hierarchies, and undocumented functions.")

    if st.button("Refresh Graph"):
        with st.spinner("Analyzing..."):
            graph_data = api("get", "/graph")
        if graph_data:
            col_a, col_b, col_c, col_d = st.columns(4)
            col_a.metric("Files", graph_data.get("num_files", 0))
            col_b.metric("Functions", graph_data.get("num_functions", 0))
            col_c.metric("Classes", graph_data.get("num_classes", 0))
            col_d.metric("Undocumented", graph_data.get("undocumented_count", 0), delta_color="inverse")

            st.markdown("**Summary:**")
            st.text(graph_data.get("summary", ""))

            undoc = graph_data.get("top_undocumented", [])
            if undoc:
                st.markdown("**Top Undocumented Functions:**")
                for item in undoc:
                    with st.expander(f"`{item['key']}` — {item['file']}:{item['line']}"):
                        intent = item.get("intent", {})
                        conf = intent.get("confidence", "Low")
                        st.markdown(
                            f"**Inferred intent:** {intent.get('intent', 'unknown')} &nbsp; {confidence_badge(conf)}",
                            unsafe_allow_html=True,
                        )
                        signals = intent.get("signals", [])
                        if signals:
                            st.markdown("**Signals:** " + ", ".join(f"`{s}`" for s in signals))
                        callers = intent.get("callers", [])
                        callees = intent.get("callees", [])
                        if callers:
                            st.caption(f"Called by: {', '.join(callers[:3])}")
                        if callees:
                            st.caption(f"Calls: {', '.join(callees[:3])}")
        else:
            st.info("Load a codebase first, then refresh.")
