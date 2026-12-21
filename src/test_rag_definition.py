import io
import os
import re
import sys
import tempfile
from contextlib import redirect_stdout
import unittest
from unittest.mock import Mock, patch

import fitz
import pandas as pd

import src.rag_pipeline as pipeline
from src import llm_generator
from src import academic_search, paper_drafter

sys.path.insert(0, os.path.dirname(__file__))
import process_paper
sys.path.pop(0)

QUESTION = "What is Retrieval-Augmented Generation?"


class RagDefinitionTests(unittest.TestCase):
    def test_real_corpus_retrieval_selects_definition_evidence(self):
        with (
            patch.object(pipeline, "generate_answer", return_value="Grounded answer") as generator,
            redirect_stdout(io.StringIO()),
        ):
            result = pipeline.answer_question(QUESTION)

        self.assertEqual(result["answer"], "Grounded answer")
        generator.assert_called_once()
        sent_evidence = generator.call_args.args[1]
        self.assertTrue(sent_evidence)
        self.assertTrue(
            any("external databases" in item["text"].lower() for item in sent_evidence),
            repr(sent_evidence),
        )
        self.assertTrue(any(item["paper_id"] == "P003" for item in sent_evidence))
        self.assertTrue(all(
            item["paper_id"] in {
                f"P{int(info['paper_number']):03d}"
                for info in pipeline.ASSOCIATED_SOURCES.values()
            }
            for item in sent_evidence
        ))
        self.assertTrue(all(item["title"] and item["doi"] and item["chunk_id"] for item in sent_evidence))
        self.assertTrue(
            any(
                item["paper_id"] == "P003"
                and item["title"] == "Retrieval-Augmented Generation for Large Language Models: A Survey"
                for item in sent_evidence
            )
        )
        self.assertTrue(all(item["page"] and item["doi"] and item["chunk_id"] for item in sent_evidence))
        self.assertTrue(
            all(pipeline.definition_score(item["text"], QUESTION) >= 3 for item in sent_evidence)
        )

    def test_citation_metadata_is_formatted_for_generation(self):
        from src.llm_generator import prepare_evidence

        evidence = {
            "text": "RAG incorporates document fragments into generative model inputs.",
            "title": "Source title",
            "paper_id": "P001",
            "page": "1",
            "authors": "Research Author",
            "year": "2025",
            "chunk_id": "P001_P1_C1",
            "doi": "https://doi.org/example",
            "paper_url": "https://example.org/paper",
        }

        prepared = prepare_evidence([evidence])[0]

        for value in (
            "Source title", "P001", "Page: 1", "Research Author",
            "2025", "P001_P1_C1", "https://doi.org/example",
            "https://example.org/paper",
        ):
            self.assertIn(value, prepared)

    def test_definition_answer_is_extractive_and_does_not_call_qwen(self):
        from src import llm_generator

        supported_sentence = (
            "RAG enables generative models to incorporate relevant document "
            "fragments into their inputs."
        )
        evidence = [{
            "text": supported_sentence,
            "score": 5,
            "title": "Source title",
            "paper_id": "P001",
            "page": "1",
            "doi": "https://doi.org/example",
        }]

        with patch.object(
            llm_generator,
            "generate_with_model",
            side_effect=AssertionError("definition must not call Qwen"),
        ):
            answer = llm_generator.generate_answer(QUESTION, evidence)

        self.assertIn(supported_sentence, answer)
        self.assertNotIn("topic modeling", answer.lower())
        self.assertNotIn("semantic similarity", answer.lower())
        self.assertNotIn("previously seen data", answer.lower())
        self.assertIn("P001", answer)
        self.assertIn("Page: 1", answer)
        self.assertIn("https://doi.org/example", answer)

    def test_unscored_definition_evidence_returns_insufficient_response(self):
        from src import llm_generator

        answer = llm_generator.generate_answer(
            QUESTION,
            [{"text": "RAG appears in a discussion of retrieval labels.", "score": 0}],
        )

        self.assertEqual(
            answer,
            "The retrieved academic evidence is insufficient "
            "to answer this question reliably.",
        )

    def test_limitation_answer_path_remains_evidence_grounded(self):
        limitation = "A limitation of RAG is that it may retrieve irrelevant document fragments."
        with patch.object(
            llm_generator,
            "generate_with_model",
            side_effect=AssertionError("limitation path should remain extractive"),
        ):
            answer = llm_generator.generate_answer(
                "What are the limitations of RAG?",
                [{
                    "text": limitation,
                    "title": "Limitations source",
                    "paper_id": "P007",
                    "page": "6",
                }],
            )

        self.assertIn(limitation, answer)
        self.assertIn("Limitations source", answer)
        self.assertIn("P007", answer)

    def test_corrected_source_mapping_excludes_mismatched_pdf_content(self):
        metadata = pd.read_csv("dataset/processed/papers_metadata.csv")
        for paper_number in (1, 2):
            metadata_row = metadata[metadata["paper_number"] == paper_number].iloc[0]
            self.assertEqual(metadata_row["download_status"], "Local PDF mismatched catalog record; quarantined. No verified PDF mapped.")
            self.assertTrue(pd.isna(metadata_row["pdf_file"]) or not str(metadata_row["pdf_file"]).strip())
            self.assertFalse((pipeline.chunks_df["paper_id"] == f"P{paper_number:03d}").any())

        arxiv = metadata[metadata["paper_number"] == 16].iloc[0]
        rows = pipeline.chunks_df[pipeline.chunks_df["paper_id"] == "P016"]
        self.assertEqual(arxiv["title"], "A RAG-Based Institutional Assistant")
        self.assertEqual(arxiv["doi"], "https://doi.org/10.48550/arXiv.2501.13880")
        self.assertEqual(arxiv["pdf_file"], "paper_016.pdf")
        self.assertEqual(len(rows), 17)
        self.assertTrue((rows["file_name"] == "paper_016.pdf").all())
        with fitz.open(os.path.join("dataset", "papers", "paper_016.pdf")) as document:
            first_page = document[0].get_text("text")
        self.assertTrue(first_page.startswith(arxiv["title"]))

    def test_downloaded_corpus_metadata_matches_its_pdf_and_chunk(self):
        metadata = pd.read_csv("dataset/processed/papers_metadata.csv")
        source = metadata.loc[metadata["paper_number"] == 3].iloc[0]
        matches = pipeline.chunks_df.loc[
            pipeline.chunks_df["chunk_id"] == "P003_P1_C1"
        ]
        self.assertEqual(len(matches), 1)
        row = matches.iloc[0]

        self.assertEqual(source["download_status"], "Downloaded")
        self.assertEqual(source["pdf_file"], "paper_003.pdf")
        self.assertEqual(row["paper_id"], "P003")
        self.assertEqual(row["file_name"], source["pdf_file"])
        self.assertEqual(row["title"], source["title"])
        self.assertEqual(row["authors"], source["authors"])
        self.assertEqual(str(row["year"]), str(source["year"]))
        self.assertEqual(row["doi"], source["doi"])
        self.assertEqual(row["paper_url"], source["paper_url"])
        self.assertEqual(row["page_number"], 1)
        self.assertEqual(row["chunk_id"], "P003_P1_C1")

        pdf_path = os.path.join("dataset", "papers", source["pdf_file"])
        with fitz.open(pdf_path) as document:
            page_text = document[0].get_text("text")
        self.assertIn(
            " ".join(str(source["title"]).split()),
            " ".join(page_text.split()),
        )
        self.assertIn(str(source["authors"].split(",")[0]), page_text)
        normalized_page = re.sub(r"\s+", " ", page_text).strip()
        normalized_chunk = re.sub(r"\s+", " ", row["text"]).strip()
        self.assertIn(normalized_chunk[:100], normalized_page)

        associated = pipeline.ASSOCIATED_SOURCES
        self.assertEqual(len(associated), 10)
        self.assertNotIn("paper_009.pdf", associated)
        for filename, info in associated.items():
            paper_id = f"P{int(info['paper_number']):03d}"
            matching_chunks = pipeline.chunks_df[
                (pipeline.chunks_df["paper_id"].astype(str) == paper_id)
                & (pipeline.chunks_df["file_name"].astype(str) == filename)
            ]
            self.assertTrue(
                os.path.isfile(os.path.join("dataset", "papers", filename)),
                filename,
            )
            self.assertFalse(matching_chunks.empty, filename)
            self.assertEqual(
                str(matching_chunks.iloc[0]["title"]).strip(),
                str(info["title"]).strip(),
            )

    def test_real_corpus_limitation_selects_multi_step_reasoning_evidence(self):
        question = "What are the limitations of Retrieval-Augmented Generation?"
        with redirect_stdout(io.StringIO()):
            result = pipeline.answer_question(question)

        self.assertTrue(result["evidence"])
        texts = [item["text"].lower() for item in result["evidence"]]
        self.assertTrue(
            any(
                "single" in text or "singular" in text
                for text in texts
            )
            and any("multi-step reasoning" in text for text in texts),
            repr(result["evidence"]),
        )
        valid_paper_ids = {
            f"P{int(info['paper_number']):03d}"
            for info in pipeline.ASSOCIATED_SOURCES.values()
        }
        self.assertTrue(
            all(item["paper_id"] in valid_paper_ids for item in result["evidence"]),
            repr(result["evidence"]),
        )
        self.assertTrue(
            any(
                item["paper_id"] == "P003"
                and str(item["page"]) == "10"
                and "multi-step reasoning" in item["text"].lower()
                for item in result["evidence"]
            ),
            repr(result["evidence"]),
        )
        self.assertNotIn(
            "To overcome challenges, Retrieval-Augmented Generation (RAG) "
            "enhances LLMs by retrieving relevant document chunks from "
            "external knowledge base through semantic similarity calculation.",
            result["answer"],
        )
        self.assertIn(
            "A single retrieval step can be inefficient and may provide too "
            "little information for complex, multi-step reasoning.",
            result["answer"],
        )
        self.assertNotIn("involves a singular", result["answer"].lower())
        self.assertIn("P003", result["answer"])
        self.assertIn("Page: 10", result["answer"])
        self.assertIn("DOI:", result["answer"])

    def test_real_corpus_research_gap_answer_selects_gaps_challenges_and_directions(self):
        question = (
            "What research gaps and future research directions are identified "
            "in Retrieval-Augmented Generation literature?"
        )
        with redirect_stdout(io.StringIO()):
            result = pipeline.answer_question(question)

        self.assertTrue(result["evidence"])
        evidence_text = "\n".join(item["text"].lower() for item in result["evidence"])
        self.assertIn("Author-stated research gaps", result["answer"])
        self.assertIn("Author-stated challenges", result["answer"])
        self.assertIn("Author-stated future directions", result["answer"])
        self.assertIn("not been accompanied by a systematic synthesis", evidence_text)
        self.assertIn("lacking analysis and summarization", evidence_text)
        self.assertIn("noise or contradictory information", evidence_text)
        self.assertIn("future research trends", evidence_text)
        self.assertIn("applicability to rag remains uncertain", evidence_text)
        self.assertIn("critical engineering challenges", evidence_text)
        self.assertIn("optimal integration of rag and fine-tuning", evidence_text)
        self.assertIn("long contexts", evidence_text)
        self.assertIn("Whether language-model scaling laws apply to RAG remains uncertain.", result["answer"])
        self.assertIn("Production RAG still needs more efficient retrieval.", result["answer"])
        self.assertIn("The optimal way to combine RAG with fine-tuning", result["answer"])
        self.assertIn("super-long contexts as a future research direction.", result["answer"])
        self.assertIn(
            "distinguished from explicit research gaps",
            result["answer"],
        )
        self.assertIn("no additional gaps are inferred", result["answer"])
        self.assertIn("P003", result["answer"])
        self.assertIn("Page: 1", result["answer"])
        self.assertIn("Page: 14", result["answer"])
        self.assertIn("Page: 15", result["answer"])
        self.assertIn("Chunk ID: P003_P1_C2", result["answer"])
        self.assertIn("Chunk ID: P003_P14_C2", result["answer"])
        self.assertIn("Chunk ID: P003_P15_C1", result["answer"])
        self.assertEqual(result["answer"].count("Chunk ID: P003_P14_C2"), 1)
        self.assertEqual(result["answer"].count("Chunk ID: P003_P15_C1"), 1)
        self.assertIn("DOI:", result["answer"])
        self.assertNotIn("Scaling laws of RAG End-to-end", result["answer"])
        self.assertNotIn("However, enhancing re- trieval efficiency", result["answer"])
        self.assertTrue(
            all(item["paper_id"] == "P003" for item in result["evidence"])
        )

    def test_selected_chunk_display_uses_page_number_column(self):
        chunk = pipeline.chunks_df.loc[
            pipeline.chunks_df["chunk_id"] == "P003_P15_C1"
        ].iloc[0].to_dict()
        cleaned_evidence = {
            "paper_id": "P003",
            "title": "RAG survey",
            "page": "15",
            "text": "Selected sentence with valid page metadata.",
        }

        with redirect_stdout(io.StringIO()) as output:
            pipeline.display_evidence([chunk], "SELECTED CHUNKS")
            pipeline.display_evidence([cleaned_evidence], "CLEAN EVIDENCE")

        self.assertEqual(output.getvalue().count("Page: 15"), 2)
        self.assertNotIn("Page: Unknown", output.getvalue())

    def test_comparison_question_requires_both_sparse_and_dense_evidence(self):
        question = (
            "What is the difference between sparse retrieval and dense retrieval "
            "in Retrieval-Augmented Generation (RAG)?"
        )
        self.assertEqual(llm_generator.question_type(question), "COMPARISON")

        generic_chunk = {
            pipeline.TEXT_COL: (
                "Retrieval-augmented generation retrieves relevant information "
                "from external sources and uses the retrieved context to support "
                "generation by a language model."
            ),
            "chunk_id": "TEST_P1_C1",
            "paper_id": "P999",
        }
        comparison_chunk = {
            pipeline.TEXT_COL: (
                "Sparse retrieval matches lexical terms using an inverted index, "
                "whereas dense retrieval encodes queries and documents as vectors "
                "to identify semantic similarity."
            ),
            "chunk_id": "TEST_P1_C2",
            "paper_id": "P999",
        }

        selected = pipeline.select_evidence(
            [generic_chunk, comparison_chunk],
            question,
        )

        self.assertEqual(
            [item["chunk_id"] for item in selected],
            ["TEST_P1_C2"],
            repr(selected),
        )

    def test_evaluation_question_selects_actual_evaluation_evidence(self):
        question = "What methods and metrics are used to evaluate RAG systems?"
        self.assertEqual(llm_generator.question_type(question), "EVALUATION")

        with (
            patch.object(
                llm_generator,
                "generate_with_model",
                side_effect=AssertionError(
                    "evaluation answers must use selected evidence verbatim"
                ),
            ),
            redirect_stdout(io.StringIO()),
        ):
            result = pipeline.answer_question(question)

        self.assertTrue(result["evidence"])
        self.assertTrue(
            all(pipeline.evaluation_evidence_score(item["text"]) > 0
                for item in result["evidence"]),
            repr(result["evidence"]),
        )
        evidence_text = "\n".join(item["text"].lower() for item in result["evidence"])
        self.assertTrue(
            any(term in evidence_text for term in ("hit rate", "mrr", "ndcg")),
            evidence_text,
        )
        self.assertTrue(
            any("faithfulness" in text or "context relevance" in text
                for text in evidence_text.splitlines()),
            evidence_text,
        )
        self.assertTrue(
            any("manual or automatic" in item["text"].lower()
                for item in result["evidence"]),
            evidence_text,
        )
        valid_paper_ids = {
            f"P{int(info['paper_number']):03d}"
            for info in pipeline.ASSOCIATED_SOURCES.values()
        }
        self.assertTrue(
            all(
                item["paper_id"] in valid_paper_ids
                and item["page"]
                and item["doi"]
                and item["chunk_id"].startswith(
                    f"{item['paper_id']}_P{item['page']}_"
                )
                for item in result["evidence"]
            ),
            repr(result["evidence"]),
        )
        self.assertIn("Hit Rate, MRR, and NDCG", result["answer"])
        self.assertIn("manual or automatic evaluation methods", result["answer"])
        self.assertIn("Page: 12", result["answer"])
        self.assertNotIn("F1", result["answer"])

    def test_long_context_question_selects_rag_long_context_discussion(self):
        question = (
            "What are the challenges and future research opportunities of "
            "combining RAG with long-context language models?"
        )
        self.assertEqual(llm_generator.question_type(question), "LONG_CONTEXT")

        with (
            patch.object(
                llm_generator,
                "generate_with_model",
                side_effect=AssertionError(
                    "long-context answers must use selected evidence verbatim"
                ),
            ),
            redirect_stdout(io.StringIO()),
        ):
            result = pipeline.answer_question(question)

        self.assertTrue(result["evidence"])
        self.assertTrue(
            any(
                item["paper_id"] == "P003"
                and item["page"] == "14"
                and "long context" in item["text"].lower()
                for item in result["evidence"]
            ),
            repr(result["evidence"]),
        )
        self.assertTrue(
            all(pipeline.long_context_evidence_score(item["text"]) > 0
                for item in result["evidence"]),
            repr(result["evidence"]),
        )
        self.assertTrue(
            any("future research trends" in item["text"].lower()
                and "super-long contexts" in item["text"].lower()
                for item in result["evidence"]),
            repr(result["evidence"]),
        )
        self.assertTrue(
            any("entire retrieval and reasoning process is observable" in item["text"].lower()
                for item in result["evidence"]),
            repr(result["evidence"]),
        )
        self.assertFalse(
            any(item["text"].lower().startswith("reasoning process is observable")
                for item in result["evidence"]),
            repr(result["evidence"]),
        )
        self.assertIn("Page: 14", result["answer"])
        self.assertNotIn("Reinforcement Learning Aggregation", result["answer"])

    def test_scaling_and_fine_tuning_questions_select_topic_specific_gaps(self):
        cases = (
            (
                "What are the unresolved research questions about scaling laws "
                "in RAG models?",
                r"scaling laws?|inverse scaling",
                "Whether language-model scaling laws apply to RAG remains uncertain.",
                "P003_P15_C1",
            ),
            (
                "What are the open research questions about combining RAG "
                "with fine-tuning?",
                r"fine[- ]tuning",
                "The optimal way to combine RAG with fine-tuning",
                "P003_P14_C2",
            ),
        )

        for question, topic_pattern, expected_claim, expected_chunk in cases:
            with redirect_stdout(io.StringIO()):
                result = pipeline.answer_question(question)

            self.assertEqual(llm_generator.question_type(question), "RESEARCH_GAP")
            self.assertTrue(result["evidence"])
            self.assertTrue(
                all(re.search(topic_pattern, item["text"], re.IGNORECASE)
                    for item in result["evidence"]),
                repr(result["evidence"]),
            )
            self.assertTrue(
                any(item["chunk_id"] == expected_chunk
                    and item["paper_id"] == "P003"
                    and item["page"] in {"14", "15"}
                    for item in result["evidence"]),
                repr(result["evidence"]),
            )
            self.assertIn(expected_claim, result["answer"])
            self.assertIn("P003", result["answer"])

    def test_production_and_robustness_questions_select_matching_challenges(self):
        cases = (
            (
                "What challenges must be addressed to make RAG systems "
                "production-ready?",
                r"retrieval efficiency|document recall|data security",
                "P003_P15_C1",
                "Page: 15",
            ),
            (
                "How does noisy or contradictory information affect RAG performance?",
                r"noise or contradictory information.*detrimentally affect",
                ("P003_P14_C1", "P003_P14_C2"),
                "Page: 14",
            ),
        )

        for question, topic_pattern, expected_chunk, expected_page in cases:
            with redirect_stdout(io.StringIO()):
                result = pipeline.answer_question(question)

            self.assertEqual(llm_generator.question_type(question), "LIMITATION")
            self.assertTrue(result["evidence"])
            self.assertTrue(
                any(
                    re.search(topic_pattern, item["text"], re.IGNORECASE)
                    and item["chunk_id"] in (
                        expected_chunk
                        if isinstance(expected_chunk, tuple)
                        else (expected_chunk,)
                    )
                    for item in result["evidence"]
                ),
                repr(result["evidence"]),
            )
            self.assertIn(expected_page, result["answer"])
            self.assertIn("P003", result["answer"])
            self.assertNotIn("github.com", result["answer"].lower())

    def test_generation_prompt_requires_selected_evidence_for_each_claim(self):
        class ModelInputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            eos_token_id = 0
            prompt = ""

            def apply_chat_template(self, messages, **kwargs):
                self.prompt = "\n".join(
                    message["content"] for message in messages
                )
                return self.prompt

            def __call__(self, prompt, **kwargs):
                return ModelInputs(input_ids=llm_generator.torch.tensor([[1, 2]]))

            def decode(self, tokens, **kwargs):
                return "A supported response."

        class Model:
            device = "cpu"

            def generate(self, **kwargs):
                return llm_generator.torch.tensor([[1, 2, 3]])

        tokenizer = Tokenizer()
        evidence_text = (
            "[Source: Evaluation paper; Paper ID: P003; Page: 12]\n"
            "Hit Rate, MRR, and NDCG are used to measure retrieval quality."
        )
        with patch.object(
            llm_generator,
            "load_model",
            return_value=(tokenizer, Model()),
        ):
            answer = llm_generator.generate_with_model(
                "What metrics evaluate RAG?",
                evidence_text,
                "EVALUATION",
            )

        self.assertEqual(answer, "A supported response.")
        self.assertIn("Every factual claim", tokenizer.prompt)
        self.assertIn("selected academic evidence", tokenizer.prompt)
        self.assertIn("no facts from model memory", tokenizer.prompt)
        self.assertIn("selected evidence is insufficient", tokenizer.prompt)
        self.assertIn("Use no outside knowledge", tokenizer.prompt)
        self.assertIn("copy one complete sentence verbatim", tokenizer.prompt)
        self.assertIn("exact source label", tokenizer.prompt)
        self.assertIn(evidence_text, tokenizer.prompt)

    def test_ungrounded_qwen_output_falls_back_to_cited_selected_evidence(self):
        question = "How does Naive RAG retrieve and use documents to generate an answer?"
        evidence = [{
            "text": (
                "Naive RAG retrieves relevant passages from documents and "
                "uses them to generate an answer."
            ),
            "title": "RAG source",
            "paper_id": "P003",
            "page": "3",
            "authors": "Research Author",
            "year": "2023",
            "chunk_id": "P003_P3_C1",
        }]
        source_label = llm_generator.prepare_evidence(evidence)[0].split("\n", 1)[0]

        self.assertTrue(llm_generator.is_generated_answer_grounded(
            f"Naive RAG retrieves relevant passages from documents. {source_label}",
            evidence,
        ))
        self.assertFalse(llm_generator.is_generated_answer_grounded(
            f"Naive RAG relies on query rewriting and F1 scores. {source_label}",
            evidence,
        ))
        self.assertFalse(llm_generator.is_generated_answer_grounded(
            "Naive RAG relies on query rewriting and F1 scores.",
            evidence,
        ))

        with patch.object(
            llm_generator,
            "generate_with_model",
            return_value=(
                "Naive RAG relies on query rewriting and F1 scores."
            ),
        ) as generator:
            answer = llm_generator.generate_answer(question, evidence)

        generator.assert_called_once()
        self.assertIn(evidence[0]["text"], answer)
        self.assertIn("P003", answer)
        self.assertIn("Page: 3", answer)
        self.assertNotIn("query rewriting", answer.lower())
        self.assertNotIn("f1", answer.lower())
        self.assertIn("Evidence fallback", answer)
        self.assertTrue(llm_generator.is_generated_answer_grounded(answer, evidence))

    def test_qwen_generation_exception_returns_labeled_cited_evidence_fallback(self):
        evidence = [{
            "text": "Retrieval methods supply relevant passages to support grounded answers.",
            "title": "RAG source",
            "paper_id": "P003",
            "page": "3",
            "chunk_id": "P003_P3_C1",
        }]
        with patch.object(
            llm_generator,
            "generate_with_model",
            side_effect=RuntimeError("model unavailable"),
        ) as generator:
            answer = llm_generator.generate_answer(
                "How do retrieval methods support grounded answers?", evidence
            )

        generator.assert_called_once()
        self.assertIn("Evidence fallback (Qwen generation unavailable; RuntimeError)", answer)
        self.assertIn("P003", answer)
        self.assertIn("Page: 3", answer)
        self.assertTrue(llm_generator.is_generated_answer_grounded(answer, evidence))

    def test_empty_qwen_output_returns_labeled_evidence_fallback(self):
        evidence = [{
            "text": "The study evaluates retrieval quality with human judgments.",
            "title": "Evaluation paper",
            "paper_id": "P003",
            "page": "4",
            "chunk_id": "P003_P4_C1",
        }]
        with patch.object(
            llm_generator,
            "generate_with_model",
            return_value="",
        ) as generator:
            answer = llm_generator.generate_answer(
                "Summarize the evidence about retrieval quality.", evidence
            )

        generator.assert_called_once()
        self.assertIn("Evidence fallback (Qwen returned an empty answer)", answer)
        self.assertIn("P003", answer)
        self.assertTrue(llm_generator.is_generated_answer_grounded(answer, evidence))

    def test_comparison_evidence_rejects_irrelevant_sentences(self):
        question = (
            "What is the difference between sparse retrieval and dense retrieval "
            "in Retrieval-Augmented Generation (RAG)?"
        )
        selected = [{
            "text": (
                "While PRCA add a pluggable reward-driven contextual adapter "
                "to enhance performance on specific tasks. "
                "Sparse retrieval matches lexical terms using an inverted index, "
                "whereas dense retrieval encodes queries and documents as vectors "
                "to identify semantic similarity."
            ),
            "paper_id": "P003",
            "title": "Retrieval-Augmented Generation Survey",
            "page": 9,
            "chunk_id": "P003_P9_C2",
        }]

        result = pipeline.extract_clean_evidence(selected, question)
        result_text = [item["text"] for item in result]

        self.assertEqual(len(result_text), 1, repr(result_text))
        self.assertIn("Sparse retrieval", result_text[0])
        self.assertIn("dense retrieval", result_text[0])
        self.assertNotIn("PRCA", result_text[0])

    def test_near_duplicate_sentences_are_removed_but_other_sources_are_kept(self):
        sentence = (
            "The retrieval workflow ranks academic passages using a dense embedding model, "
            "then reranks the selected candidates to improve relevance for evidence-grounded answers."
        )
        near_duplicate = sentence.replace("ranks academic", "ranked academic")
        selected = [
            {"text": sentence, "paper_id": "P1", "title": "First source", "page": 2, "chunk_id": "P1_C1"},
            {"text": near_duplicate, "paper_id": "P1", "title": "First source", "page": 3, "chunk_id": "P1_C2"},
            {"text": sentence, "paper_id": "P2", "title": "Second source", "page": 1, "chunk_id": "P2_C1"},
        ]

        result = pipeline.extract_clean_evidence(
            selected, "Describe the retrieval workflow."
        )

        assert [item["paper_id"] for item in result] == ["P1", "P2"]

    def test_exact_evidence_match_rejects_claims_that_only_share_keywords(self):
        evidence = [{
            "text": "RAG may not improve retrieval quality when indexed documents are poor.",
            "title": "RAG source",
            "paper_id": "P003",
            "page": "4",
        }]
        source_label = llm_generator.prepare_evidence(evidence)[0].split("\n", 1)[0]

        self.assertFalse(
            llm_generator.is_generated_answer_grounded(
                f"RAG improves retrieval quality when indexed documents are poor. {source_label}",
                evidence,
            )
        )

    def test_openalex_discovery_normalizes_metadata_and_abstract_without_download_claim(self):
        response = Mock()
        response.json.return_value = {
            "results": [{
                "id": "https://openalex.org/W1",
                "display_name": "Grounded Retrieval Study",
                "publication_year": 2025,
                "doi": "https://doi.org/10.1234/example",
                "primary_location": {
                    "landing_page_url": "https://example.org/article",
                    "pdf_url": None,
                },
                "open_access": {"is_oa": True},
                "authorships": [{
                    "author": {"display_name": "A. Researcher"},
                }],
                "abstract_inverted_index": {
                    "Evidence": [0],
                    "supports": [1],
                    "grounded": [2],
                    "answers.": [3],
                },
            }]
        }
        with patch.object(academic_search.requests, "get", return_value=response) as get:
            papers = academic_search.search_academic_papers("grounded retrieval", 3)

        get.assert_called_once()
        self.assertEqual(papers[0]["openalex_id"], "https://openalex.org/W1")
        self.assertEqual(papers[0]["abstract"], "Evidence supports grounded answers.")
        self.assertEqual(papers[0]["authors"], "A. Researcher")
        self.assertEqual(papers[0]["url"], "https://example.org/article")
        self.assertEqual(papers[0]["discovery_status"], "metadata_discovered")
        self.assertEqual(papers[0]["download_status"], "not_downloaded_by_discovery")
        self.assertEqual(
            papers[0]["processing_status"],
            "not_processed_by_discovery",
        )
        self.assertEqual(get.call_args.kwargs["timeout"], 20)
        with self.assertRaises(ValueError):
            academic_search.search_academic_papers(" ", 3)

    def test_openalex_local_ranking_uses_the_supplied_topic(self):
        exact_topic = "A RAG-Based Institutional Assistant"
        self.assertGreater(
            academic_search.calculate_relevance_score(
                exact_topic, exact_topic
            ),
            academic_search.calculate_relevance_score(
                "The Development of a RAG-Based Artificial Intelligence Research Assistant",
                exact_topic,
            ),
        )
        self.assertEqual(
            academic_search.calculate_relevance_score(
                "A RAG-Based Institutional Assistant",
                "Roman Empire trade with Mars",
            ),
            0,
        )

    def test_paper_outline_cites_source_excerpt_and_marks_missing_sections(self):
        evidence = [
            {
                "text": "RAG retrieves relevant passages from external knowledge sources.",
                "title": "Retrieval study",
                "paper_id": "P003",
                "page": "3",
                "authors": "A. Author",
                "year": "2023",
                "chunk_id": "P003_P3_C1",
                "doi": "https://doi.org/example",
            },
            {
                "text": "Future research should explore robustness to noisy retrieval.",
                "title": "Robustness study",
                "paper_id": "P004",
                "page": "8",
                "authors": "B. Author",
                "year": "2024",
                "chunk_id": "P004_P8_C2",
            },
        ]

        draft = paper_drafter.build_paper_draft("RAG robustness", evidence)

        self.assertEqual(draft["source_count"], 2)
        self.assertEqual(draft["evidence_count"], 2)
        self.assertEqual(len(draft["sections"]["Author-stated future directions"]), 1)
        self.assertIn(
            "P004; Page: 8; Authors: B. Author; Year: 2024; Chunk ID: P004_P8_C2",
            draft["sections"]["Author-stated future directions"][0],
        )
        self.assertFalse(draft["sections"]["Abstract"])
        self.assertFalse(draft["sections"]["Keywords"])
        self.assertIn("Abstract", draft["missing_sections"])
        self.assertIn("Proposed methodology", draft["missing_sections"])
        self.assertTrue(any("https://doi.org/example" in item for item in draft["references"]))

    def test_unrelated_question_returns_insufficient_evidence(self):
        with redirect_stdout(io.StringIO()):
            result = pipeline.answer_question(
                "What is the history of the Roman Empire's trade with Mars?"
            )

        self.assertEqual(
            llm_generator.question_type(result["question"]),
            "GENERAL",
        )
        self.assertEqual(result["evidence"], [])
        self.assertIn("insufficient", result["answer"].lower())

    def test_multiple_questions_and_question_errors_do_not_end_cli_loop(self):
        questions = iter([
            "first question",
            "question that fails",
            "last question",
            "exit",
        ])
        answered = []

        def answer(question):
            answered.append(question)
            if question == "question that fails":
                raise RuntimeError("expected test error")

        with (
            patch("builtins.input", side_effect=lambda _: next(questions)),
            patch.object(pipeline, "answer_question", side_effect=answer),
            redirect_stdout(io.StringIO()) as output,
        ):
            pipeline.main()

        self.assertEqual(
            answered,
            ["first question", "question that fails", "last question"],
        )
        self.assertIn("Error processing this question: expected test error", output.getvalue())
        self.assertIn("Closing RAG Academic Research Assistant.", output.getvalue())

    def test_gap_generation_does_not_call_qwen_or_infer_unstated_gaps(self):
        evidence = [{
            "text": (
                "Developing new RAG methods in the context of super-long "
                "contexts is one of the future research trends."
            ),
            "title": "Research source",
            "paper_id": "P003",
            "page": 14,
            "authors": "Research Author",
            "year": "2023",
            "chunk_id": "P003_P14_C2",
            "doi": "https://doi.org/example",
            "paper_url": "https://example.org/paper",
        }]

        with patch.object(
            llm_generator,
            "generate_with_model",
            side_effect=AssertionError("research-gap answers must stay extractive"),
        ):
            answer = llm_generator.generate_answer(
                "What research gaps exist in Retrieval-Augmented Generation?",
                evidence,
            )

        self.assertIn("Author-stated future directions", answer)
        self.assertIn("do not explicitly state a research gap", answer)
        self.assertIn("P003_P14_C2", answer)
        self.assertIn("https://doi.org/example", answer)
        self.assertIn("https://example.org/paper", answer)
        self.assertNotIn("unexplored", answer.lower())

    def test_cpu_model_loading_does_not_use_automatic_device_offload(self):
        with (
            patch.object(llm_generator.torch.cuda, "is_available", return_value=False),
            patch.object(llm_generator.AutoTokenizer, "from_pretrained", return_value=object()),
            patch.object(llm_generator.AutoModelForCausalLM, "from_pretrained") as loader,
            patch.object(llm_generator, "_tokenizer", None),
            patch.object(llm_generator, "_model", None),
        ):
            model = Mock()
            loader.return_value = model
            tokenizer, loaded_model = llm_generator.load_model()

        self.assertIsNotNone(tokenizer)
        self.assertIs(loaded_model, model)
        self.assertNotIn("device_map", loader.call_args.kwargs)

    def test_processor_requires_explicit_metadata_file_association(self):
        metadata = pd.read_csv("dataset/processed/papers_metadata.csv")
        associated = process_paper.get_associated_papers(
            metadata,
            os.path.join("dataset", "papers"),
        )
        associated_names = {name for name, _ in associated}

        self.assertNotIn("paper_001.pdf", associated_names)
        self.assertNotIn("paper_002.pdf", associated_names)

        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = os.path.join(temporary_directory, "paper_007.pdf")
            with open(pdf_path, "wb") as pdf_file:
                pdf_file.write(b"%PDF test fixture")

            valid_metadata = pd.DataFrame([{
                "paper_number": 7,
                "pdf_file": "paper_007.pdf",
                "download_status": "Downloaded",
                "title": "Associated source",
            }])
            result = process_paper.get_associated_papers(
                valid_metadata,
                temporary_directory,
            )

        self.assertEqual(result[0][0], "paper_007.pdf")
        self.assertEqual(result[0][1]["title"], "Associated source")

    def test_actual_reference_chunk_is_rejected(self):
        rows = pipeline.chunks_df[
            pipeline.chunks_df["chunk_id"] == "P003_P17_C1"
        ]
        self.assertFalse(rows.empty, "Expected reference chunk is missing from corpus")
        reference = rows.iloc[0].to_dict()

        self.assertTrue(pipeline.is_reference_chunk(reference[pipeline.TEXT_COL]))
        self.assertEqual(pipeline.select_evidence([reference], QUESTION), [])

    def test_reference_only_retrieval_returns_insufficient_evidence(self):
        reference = pipeline.chunks_df[
            pipeline.chunks_df["chunk_id"] == "P003_P17_C1"
        ].iloc[0].to_dict()

        with (
            patch.object(pipeline, "retrieve_candidates", return_value=[reference]),
            patch.object(pipeline, "generate_answer") as generator,
            redirect_stdout(io.StringIO()),
        ):
            result = pipeline.answer_question(QUESTION)

        self.assertEqual(result["evidence"], [])
        self.assertIn("insufficient", result["answer"].lower())
        generator.assert_not_called()


if __name__ == "__main__":
    unittest.main()


