from pathlib import Path
from types import SimpleNamespace

import fitz
from streamlit.testing.v1 import AppTest


def test_cached_pipeline_loader_initializes_deferred_models(monkeypatch):
    import app as app_module
    import streamlit as _st
    from streamlit.delta_generator_singletons import context_dg_stack as _dg_stack
    _st._main._form_data = None
    for _dg in _dg_stack.get(): _dg._form_data = None
    import src.rag_pipeline as pipeline

    initialized = []
    monkeypatch.setattr(
        pipeline,
        "ensure_resources_loaded",
        lambda: initialized.append(True),
    )
    app_module.load_models.clear()
    try:
        assert app_module.load_models() is pipeline
        assert initialized == [True]
    finally:
        app_module.load_models.clear()


def test_app_renders_all_workflows_without_loading_models_or_calling_network():
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()

    assert not app.exception
    tab_names = [tab.label for tab in app.tabs]
    assert "Research Q&A" in tab_names
    assert "Scholarly discovery" in tab_names
    assert "Multi-paper research" in tab_names
    assert any(button.label == "Search OpenAlex and Crossref" for button in app.button)
    assert "Draft a project report" in app.selectbox(key="upload_task").options


def test_app_multistep_workbench_with_mocked_external_content(monkeypatch):
    import src
    from src import academic_search, research_workflow

    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(
        (72, 72, 520, 760),
        "RAG evaluation study. Our objective is to study retrieval methods. "
        "We evaluate performance on a dataset. A limitation is noisy evidence. "
        "Future research should examine evidence recall in academic assistants.",
    )
    pdf_bytes = document.tobytes()
    document.close()
    record = {
        "openalex_id": "https://openalex.org/W123",
        "title": "RAG evaluation study",
        "authors": "Research Author",
        "year": 2025,
        "doi": "https://doi.org/10.1000/workbench",
        "url": "https://doi.org/10.1000/workbench",
        "pdf_url": "https://example.org/paper.pdf",
        "abstract": "",
        "source_database": "OpenAlex",
    }

    class Embedder:
        def encode(self, texts, convert_to_numpy=True):
            import numpy as np

            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    class Reranker:
        def predict(self, pairs):
            return [1.0] * len(pairs)

    class ApiResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    openalex_payload = {
        "results": [{
            "id": record["openalex_id"],
            "display_name": record["title"],
            "publication_year": record["year"],
            "doi": record["doi"],
            "primary_location": {
                "landing_page_url": record["url"],
                "pdf_url": record["pdf_url"],
            },
            "open_access": {"is_oa": True},
            "authorships": [{"author": {"display_name": "Research Author"}}],
            "abstract_inverted_index": {"RAG": [0], "evaluation": [1], "study.": [2]},
        }],
    }
    crossref_payload = {
        "message": {"items": [{
            "title": [record["title"]],
            "author": [{"given": "Research", "family": "Author"}],
            "published-print": {"date-parts": [[2025]]},
            "DOI": "10.1000/workbench",
            "URL": record["url"],
            "abstract": "<jats:p>RAG evaluation study abstract.</jats:p>",
            "link": [{"URL": record["pdf_url"], "content-type": "application/pdf"}],
        }]},
    }
    requested_sources = []

    def mocked_api_get(url, **kwargs):
        requested_sources.append(url)
        return ApiResponse(
            openalex_payload if "openalex.org" in url else crossref_payload
        )

    def grounded_answer(question, evidence):
        from src.llm_generator import prepare_evidence

        label = prepare_evidence(evidence)[0].split("\n", 1)[0]
        return f'{evidence[0]["text"]} {label}'

    monkeypatch.setattr(academic_search.requests, "get", mocked_api_get)
    monkeypatch.setattr(research_workflow, "download_pdf_bytes", lambda url: pdf_bytes)
    monkeypatch.setattr(
        src,
        "rag_pipeline",
        SimpleNamespace(
            embedding_model=Embedder(),
            reranker=Reranker(),
            generate_answer=grounded_answer,
        ),
        raising=False,
    )
    # Streamlit's resource cache can retain the real, expensive model pipeline
    # from another AppTest. Clear this zero-argument loader cache so this test
    # exercises the mocked generator and reranker above.
    import app as app_module
    import streamlit as _st
    from streamlit.delta_generator_singletons import context_dg_stack as _dg_stack
    _st._main._form_data = None
    for _dg in _dg_stack.get(): _dg._form_data = None
    app_module.load_models.clear()

    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="workbench_topic").set_value("RAG evaluation")
    app.button(key="workbench_search").click().run()
    assert not app.exception
    assert len(requested_sources) == 2
    discovered = app.session_state["workbench_results"]
    assert len(discovered) == 1
    assert "OpenAlex" in discovered[0]["source_database"]
    assert "Crossref" in discovered[0]["source_database"]
    assert app.multiselect(key="workbench_selected").value == []
    selected_opts = list(app.multiselect(key="workbench_selected").options)
    app.multiselect(key="workbench_selected").set_value(selected_opts).run()
    deep_mode = next(
        opt for opt in app.radio(key="workbench_mode").options if opt.startswith("Deep")
    )
    app.radio(key="workbench_mode").set_value(deep_mode).run()
    app.button(key="workbench_analyze").click().run()

    assert not app.exception
    assert any("full-text PDFs" in item.value for item in app.success)
    assert any("text-support screen passed" in item.value for item in app.success)
    assert any(button.label == "Download evidence-based draft (Markdown)" for button in app.get("download_button"))
    assert any(button.label == "Download comparison evidence (CSV)" for button in app.get("download_button"))
    assert any(button.label == "Download single-paper analysis (PDF)" for button in app.get("download_button"))
    assert any(button.label == "Download complete topic research report (Markdown)" for button in app.get("download_button"))
    assert app.session_state["workbench_analysis"]["gaps"]["future_directions"]
    assert app.get("dataframe")

    app.button(key="reset_workbench").click().run()
    assert "workbench_analysis" not in app.session_state
    assert app.text_input(key="workbench_topic").value == ""
    assert not app.exception


def test_uploaded_pdf_streamlit_workflow_keeps_template_out_of_evidence(monkeypatch):
    import src
    from src import llm_generator

    document = fitz.open()
    page = document.new_page()
    page.insert_textbox((72, 72, 520, 760), "Research on retrieval. Our objective studies retrieval methods. We evaluate a dataset. A limitation is noisy evidence.")
    paper_bytes = document.tobytes()
    document.close()
    template = fitz.open()
    page = template.new_page()
    page.insert_textbox((72, 72, 520, 760), "1 Introduction\n2 Methodology\n3 Results")
    template_bytes = template.tobytes()
    template.close()

    class Embedder:
        def encode(self, texts, convert_to_numpy=True):
            import numpy as np
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    class Reranker:
        def predict(self, pairs):
            return [1.0] * len(pairs)

    monkeypatch.setattr(src, "rag_pipeline", SimpleNamespace(embedding_model=Embedder(), reranker=Reranker()), raising=False)
    monkeypatch.setattr(llm_generator, "generate_answer", lambda question, evidence: evidence[0]["text"])

    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.get("file_uploader")[0].set_value([
        ("study.pdf", paper_bytes, "application/pdf"),
        ("conference_template.pdf", template_bytes, "application/pdf"),
    ]).run()
    app.selectbox(key="upload_role_1").set_value("Research paper")
    app.run()
    app.selectbox(key="upload_template").set_value("2:conference_template.pdf")
    app.text_input(key="upload_question").set_value("What methods are reported?")
    app.button(key="process_uploaded_pdfs").click().run()

    assert not app.exception
    assert any(button.label == "Download single-paper analysis (PDF)" for button in app.get("download_button"))
    assert any(button.label == "Download draft (PDF)" for button in app.get("download_button"))
    assert app.get("dataframe")
    uploaded_analysis = app.session_state["uploaded_analysis"]
    assert uploaded_analysis["template"]["title"] == "conference_template.pdf"
    assert uploaded_analysis["template"]["role"] == "Conference template"
    assert {chunk["role"] for chunk in uploaded_analysis["chunks"]} == {"Research paper"}
    assert uploaded_analysis["headings"][:2] == ["1 Introduction", "2 Methodology"]

    app.button(key="reset_upload_form").click().run()
    assert "uploaded_analysis" not in app.session_state
    assert app.text_input(key="upload_question").value == ""
    assert app.get("file_uploader")[0].key == "research_pdf_uploads"


def test_uploaded_pdf_builtin_conference_dissertation_and_project_drafts(monkeypatch):
    import src
    from src import llm_generator

    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(
        (72, 72, 520, 760),
        "Research on retrieval. Our objective studies retrieval methods. "
        "We evaluate a dataset. A limitation is noisy evidence.",
    )
    pdf_bytes = document.tobytes()
    document.close()

    class Embedder:
        def encode(self, texts, convert_to_numpy=True):
            import numpy as np
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    class Reranker:
        def predict(self, pairs):
            return [1.0] * len(pairs)

    monkeypatch.setattr(src, "rag_pipeline", SimpleNamespace(embedding_model=Embedder(), reranker=Reranker()), raising=False)
    monkeypatch.setattr(llm_generator, "generate_answer", lambda question, evidence: evidence[0]["text"])

    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.get("file_uploader")[0].set_value(("study.pdf", pdf_bytes, "application/pdf")).run()
    app.selectbox(key="upload_role_1").set_value("Research paper").run()
    app.text_input(key="upload_question").set_value("retrieval research draft")

    expected_first_sections = {
        "Draft a conference paper": "Abstract",
        "Draft a dissertation": "Abstract",
        "Draft a project report": "Abstract",
    }
    for task, expected_first in expected_first_sections.items():
        app.selectbox(key="upload_task").set_value(task)
        app.button(key="process_uploaded_pdfs").click().run()
        assert not app.exception
        draft = app.session_state["uploaded_analysis"]["draft"]
        assert next(iter(draft["sections"])) == expected_first
        assert draft["template_applied"]

    assert list(app.session_state["uploaded_analysis"]["draft"]["sections"])[5] == "Implementation"


def test_clear_question_and_upload_reset_controls_are_safe():
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_area(key="research_question").set_value("What datasets are used?").run()
    app.button(key="clear_research_question").click().run()
    assert app.text_area(key="research_question").value == ""

    app.text_input(key="upload_question").set_value("Draft a report").run()
    app.button(key="reset_upload_form").click().run()
    assert app.text_input(key="upload_question").value == ""
    assert not app.exception


def test_gap_outline_has_reset_control():
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="draft_topic").set_value("retrieval research")
    app.text_area(key="draft_questions").set_value("Find limitations")
    app.session_state["draft_evidence"] = [{"text": "stale"}]
    app.button(key="reset_gap_outline").click().run()

    assert app.text_input(key="draft_topic").value == ""
    assert "What is the topic" in app.text_area(key="draft_questions").value
    assert "draft_evidence" not in app.session_state
    assert not app.exception


def test_workbench_reset_clears_claim_and_citation_inputs():
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="workbench_topic").set_value("retrieval")
    app.button(key="reset_workbench").click().run()

    assert app.text_input(key="workbench_topic").value == ""
    assert app.session_state["workbench_claim"] == ""
    assert "workbench_citations" not in app.session_state
    assert not app.exception


def test_clear_question_works_after_answer_result(monkeypatch):
    import src

    result = {"answer": "Evidence supports the answer.", "answer_origin": "mocked", "evidence": []}
    monkeypatch.setattr(src, "rag_pipeline", SimpleNamespace(answer_question=lambda question: result, index=SimpleNamespace(ntotal=3)), raising=False)
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_area(key="research_question").set_value("What is supported?")
    app.button(key="generate_research_answer").click().run()
    assert not app.exception
    app.button(key="clear_research_question").click().run()
    assert app.text_area(key="research_question").value == ""
    assert not app.exception


def test_new_discovery_search_clears_results_after_search(monkeypatch):
    from src import academic_search

    record = {"title": "A discovered paper", "authors": "A. Author", "year": 2025, "doi": "10.1000/test", "url": "https://doi.org/10.1000/test", "abstract": "Abstract", "pdf_url": ""}
    calls = []
    monkeypatch.setattr(
        academic_search,
        "search_across_sources",
        lambda topic, max_results: (calls.append((topic, max_results)) or [record], []),
    )
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="discovery_topic").set_value("retrieval")
    app.button(key="search_openalex").click().run()
    assert app.session_state["openalex_results"]
    assert calls == [("retrieval", 20)]

    app.button(key="reset_discovery").click().run()

    assert app.text_input(key="discovery_topic").value == ""
    assert "openalex_results" not in app.session_state
    assert not app.exception


def test_discovery_reports_partial_source_failures(monkeypatch):
    from src import academic_search

    record = {"title": "OpenAlex paper", "source_database": "OpenAlex", "abstract": "Indexed abstract"}
    monkeypatch.setattr(
        academic_search,
        "search_across_sources",
        lambda topic, max_results: ([record], ["Crossref: request timed out"]),
    )
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="discovery_topic").set_value("retrieval")
    app.button(key="search_openalex").click().run()

    assert not app.exception
    assert app.session_state["openalex_results"] == [record]
    assert any("Crossref: request timed out" in warning.value for warning in app.warning)


def test_clear_upload_selection_rotates_uploader_state():
    document = fitz.open()
    document.new_page()
    pdf_bytes = document.tobytes()
    document.close()
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.get("file_uploader")[0].set_value(("paper.pdf", pdf_bytes, "application/pdf")).run()
    assert any(button.key == "clear_upload_selection" for button in app.button)

    app.button(key="clear_upload_selection").click().run()

    assert not app.exception
    assert app.get("file_uploader")[0].key == "research_pdf_uploads_1"


def test_unreadable_uploaded_pdf_reports_document_specific_failure():
    document = fitz.open()
    document.new_page()
    pdf_bytes = document.tobytes()
    document.close()
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.get("file_uploader")[0].set_value(("scanned_paper.pdf", pdf_bytes, "application/pdf")).run()
    app.selectbox(key="upload_role_1").set_value("Research paper")
    app.text_input(key="upload_question").set_value("Find the research gaps")
    app.button(key="process_uploaded_pdfs").click().run()

    assert not app.exception
    assert any("scanned_paper.pdf" in warning.value and "OCR, which is not configured" in warning.value for warning in app.warning)
    assert "uploaded_analysis" not in app.session_state
    assert app.session_state["uploaded_processing_report"]["documents"][0]["content_status"].startswith("no extractable text")


def test_uploaded_multi_paper_analysis_includes_successes_and_reports_partial_failure(monkeypatch):
    import src
    from src import llm_generator

    def make_pdf(text):
        document = fitz.open()
        page = document.new_page()
        page.insert_textbox((72, 72, 520, 760), text)
        content = document.tobytes()
        document.close()
        return content

    first = make_pdf("First paper. Our objective studies retrieval methods. A limitation is noisy evidence.")
    second = make_pdf("Second paper. Our methodology evaluates a benchmark. Future work should study recall.")
    blank_doc = fitz.open()
    blank_doc.new_page()
    unreadable = blank_doc.tobytes()
    blank_doc.close()

    class Embedder:
        def encode(self, texts, convert_to_numpy=True):
            import numpy as np
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    class Reranker:
        def predict(self, pairs):
            return [1.0] * len(pairs)

    monkeypatch.setattr(src, "rag_pipeline", SimpleNamespace(embedding_model=Embedder(), reranker=Reranker()), raising=False)
    monkeypatch.setattr(llm_generator, "generate_answer", lambda question, evidence: evidence[0]["text"])
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.get("file_uploader")[0].set_value([
        ("paper_one.pdf", first, "application/pdf"),
        ("paper_two.pdf", second, "application/pdf"),
        ("scanned_appendix.pdf", unreadable, "application/pdf"),
    ]).run()
    for number in (1, 2, 3):
        app.selectbox(key=f"upload_role_{number}").set_value("Research paper")
    app.text_input(key="upload_question").set_value("What research gaps remain?")
    app.button(key="process_uploaded_pdfs").click().run()

    assert not app.exception
    analysis = app.session_state["uploaded_analysis"]
    assert len(analysis["papers"]) == 2
    assert len(analysis["comparison"]) == 2
    assert any(button.label == "Download comparison report (PDF)" for button in app.get("download_button"))
    assert any("scanned_appendix.pdf" in warning.value for warning in app.warning)


def test_workbench_reports_every_selected_paper_when_none_has_content(monkeypatch):
    from src import academic_search

    record = {
        "openalex_id": "https://openalex.org/Wunavailable",
        "title": "Metadata only paper",
        "authors": "",
        "year": None,
        "doi": "",
        "url": "https://example.org/record",
        "pdf_url": None,
        "abstract": "",
        "source_database": "OpenAlex",
    }
    monkeypatch.setattr(
        academic_search,
        "search_across_sources",
        lambda topic, max_results: ([record], []),
    )
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="workbench_topic").set_value("research assistant").run()
    app.button(key="workbench_search").click().run()
    selected_opts = list(app.multiselect(key="workbench_selected").options)
    app.multiselect(key="workbench_selected").set_value(selected_opts).run()
    app.button(key="workbench_analyze").click().run()

    assert not app.exception
    assert any("None of the selected records" in item.value for item in app.warning)
    assert "workbench_availability" in app.session_state
    assert app.session_state["workbench_availability"]["papers"][0]["content_status"] == "unavailable"
    assert not app.error


def test_gap_outline_queries_include_the_entered_topic(monkeypatch):
    import importlib
    import streamlit as st

    seen_questions = []

    def answer_question(question):
        seen_questions.append(question)
        return {"evidence": []}

    pipeline = importlib.import_module("src.rag_pipeline")
    monkeypatch.setattr(pipeline, "answer_question", answer_question)
    st.cache_resource.clear()
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="draft_topic").set_value("RAG academic research tools")
    app.text_area(key="draft_questions").set_value("What methods are reported?")
    app.button(key="retrieve_draft_evidence").click().run()

    assert not app.exception
    assert len(seen_questions) == 1
    assert "RAG academic research tools" in seen_questions[0]


def test_workbench_keeps_abstract_only_partial_success(monkeypatch):
    import numpy as np
    import streamlit as st
    import src
    from src import academic_search
    from src.llm_generator import prepare_evidence

    records = [
        {
            "openalex_id": "https://openalex.org/Wabstract",
            "title": "Abstract-only retrieval study",
            "authors": "A. Researcher",
            "year": 2025,
            "doi": "10.1000/abstract-only",
            "url": "https://example.org/abstract-only",
            "pdf_url": None,
            "abstract": "This study evaluates retrieval methods. The authors report a limitation in evidence recall.",
            "source_database": "OpenAlex",
        },
        {
            "openalex_id": "https://openalex.org/Wunavailable2",
            "title": "Unavailable retrieval study",
            "authors": "B. Researcher",
            "year": 2024,
            "doi": "10.1000/unavailable",
            "url": "https://example.org/unavailable",
            "pdf_url": None,
            "abstract": "",
            "source_database": "Crossref",
        },
    ]

    class Embedder:
        def encode(self, texts, convert_to_numpy=True):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    def grounded_answer(question, evidence):
        label = prepare_evidence(evidence)[0].split("\n", 1)[0]
        return f"{evidence[0]['text']} {label}"

    monkeypatch.setattr(
        academic_search,
        "search_across_sources",
        lambda topic, max_results: (records, []),
    )
    monkeypatch.setattr(
        src,
        "rag_pipeline",
        SimpleNamespace(
            embedding_model=Embedder(),
            reranker=None,
            generate_answer=grounded_answer,
        ),
        raising=False,
    )
    st.cache_resource.clear()
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="workbench_topic").set_value("retrieval evidence").run()
    app.button(key="workbench_search").click().run()
    selected_opts = list(app.multiselect(key="workbench_selected").options)
    app.multiselect(key="workbench_selected").set_value(selected_opts).run()
    deep_mode = next(
        opt for opt in app.radio(key="workbench_mode").options if opt.startswith("Deep")
    )
    app.radio(key="workbench_mode").set_value(deep_mode).run()
    app.button(key="workbench_analyze").click().run()

    assert not app.exception
    analysis = app.session_state["workbench_analysis"]
    assert len(analysis["papers"]) == 2
    assert len(analysis["chunks"]) > 0
    assert {paper["content_status"] for paper in analysis["papers"]} == {
        "indexed_abstract", "unavailable"
    }
    assert any("Prepared 1 of 2 selected records" in item.value for item in app.success)


def test_uploaded_task_reset_keeps_upload_selection():
    document = fitz.open()
    document.new_page()
    pdf_bytes = document.tobytes()
    document.close()
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.get("file_uploader")[0].set_value(
        ("paper.pdf", pdf_bytes, "application/pdf")
    ).run()
    uploader_key = app.get("file_uploader")[0].key

    app.text_input(key="upload_question").set_value("Draft a paper").run()
    app.button(key="reset_upload_form").click().run()

    assert not app.exception
    assert app.get("file_uploader")[0].key == uploader_key
    assert app.selectbox(key="upload_task").value == "Answer a question"


def test_new_workbench_search_drops_old_record_selection(monkeypatch):
    from src import academic_search

    first = {
        "title": "First retrieval study", "authors": "A. Author", "year": 2024,
        "doi": "10.1000/first", "url": "https://example.org/first",
        "abstract": "First abstract", "pdf_url": None, "source_database": "OpenAlex",
    }
    second = {
        "title": "Second retrieval study", "authors": "B. Author", "year": 2025,
        "doi": "10.1000/second", "url": "https://example.org/second",
        "abstract": "Second abstract", "pdf_url": None, "source_database": "Crossref",
    }
    response = [[first]]
    monkeypatch.setattr(
        academic_search,
        "search_across_sources",
        lambda topic, max_results: (response[0], []),
    )
    project_root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    app.text_input(key="workbench_topic").set_value("first topic").run()
    app.button(key="workbench_search").click().run()
    first_options = list(app.multiselect(key="workbench_selected").options)
    assert app.multiselect(key="workbench_selected").value == []
    assert len(first_options) == 1 and "First retrieval study" in first_options[0]
    app.multiselect(key="workbench_selected").set_value(first_options).run()
    first_selection = app.multiselect(key="workbench_selected").value
    assert len(first_selection) == 1 and "First retrieval study" in first_selection[0]

    response[0] = [second]
    app.text_input(key="workbench_topic").set_value("second topic").run()
    app.button(key="workbench_search").click().run()

    assert not app.exception
    selected = app.multiselect(key="workbench_selected").value
    second_options = list(app.multiselect(key="workbench_selected").options)
    assert selected == []
    assert len(second_options) == 1 and "Second retrieval study" in second_options[0]
    assert all("First retrieval study" not in label for label in second_options)
    assert "second topic" in app.text_input(key="workbench_question").value
