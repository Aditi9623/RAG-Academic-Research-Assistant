from src.llm_generator import question_type


def test_dataset_question_category():
    assert question_type("Which datasets and benchmarks did the papers use?") == "DATASET"


def test_technique_question_category():
    assert question_type("Which retrieval techniques do the papers report?") == "TECHNIQUE"


def test_metric_question_category():
    assert question_type("Which evaluation metrics were used in the experiments?") == "EVALUATION"


def test_general_research_question_category():
    assert question_type("Explain the applications discussed in the retrieved papers.") == "GENERAL"


def test_definition_question_category():
    assert question_type("What is retrieval-augmented generation?") == "DEFINITION"


def test_mixed_dataset_and_metric_question_uses_evaluation_priority():
    # Document the current classifier priority for a mixed-intent question.
    assert question_type("Which datasets and metrics are reported?") == "EVALUATION"


def test_broad_uploaded_paper_analysis_category():
    question = (
        "Analyze the uploaded research paper. Summarize its research problem, "
        "objectives, methodology, datasets, evaluation metrics, key findings, "
        "limitations, and future work. Include page-number citations."
    )
    assert question_type(question) == "PAPER_ANALYSIS"


def test_specific_limitations_question_remains_limitation():
    assert question_type("What are the limitations of RAG?") == "LIMITATION"
