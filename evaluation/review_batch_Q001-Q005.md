# Human review batch: Q001–Q005

**Status: all relevance suggestions are PENDING HUMAN REVIEW.** Nothing in this report changes `annotation_worksheet.csv`, and no suggested grade is ground truth. The paired `review_batch_Q001-Q005.csv` is a decision sheet: choose APPROVE, REJECT, or REVISE, then enter the human-assigned grade and notes. The remaining questions have not been reviewed.

**Source-correction follow-up:** the local P001/P002 misattributed PDFs and chunks described below have since been corrected: the valid arXiv paper is now P016, PLOS P002 has no local PDF/chunk mapping, and P011 catalog authors/title now match the ACL record. The contemporaneous audit trail is in `dataset/processed/source_mapping_audit.csv`; the warnings below document the evidence found during the original review.

## How to review

Suggested grades use the worksheet's 0–3 scale: 3 = directly answers the question; 2 = substantively relevant but narrower or indirect; 1 = peripheral context; 0 = not relevant. These are prompts for a reviewer, not labels. Check whether the quoted/source-located material actually answers the wording of each question. Approve or reject each row independently.

## Candidate source records and abstracts

Abstracts below are concise paraphrases of the linked publisher or repository abstracts. DOI landing pages were checked against the named scholarly record. The evidence descriptions point to the project's processed source chunks where those chunks match the paper, or to a section of the publisher record when they do not.

### P003 — Retrieval-Augmented Generation for Large Language Models: A Survey

**Authors:** Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang. **Year:** 2023 preprint. **DOI:** [10.48550/arXiv.2312.10997](https://doi.org/10.48550/arxiv.2312.10997). [Official arXiv record and abstract](https://arxiv.org/abs/2312.10997).

**Abstract (paraphrased):** The survey describes RAG as connecting LLMs to external databases to address hallucination, stale knowledge, and opaque reasoning. It organizes methods around retrieval, generation, and augmentation, surveys Naive, Advanced, and Modular RAG, and reviews evaluation, challenges, and future work.

**Project evidence:** The matching PDF is in `dataset/papers/paper_003.pdf`; its extracted text is in `dataset/processed/chunks.csv`. `P003_P1_C1` contains the abstract and the three-part organization. `P003_P3_C2` describes Advanced RAG pre-retrieval and post-retrieval work. `P003_P5_C1` discusses hybrid keyword/semantic/vector retrieval. `P003_P9_C1` discusses complementary sparse and dense retrieval. `P003_P10_C2` describes iterative retrieval. These are page/chunk references, not independently verified publisher pagination.

### P002 — Retrieval augmented generation for large language models in healthcare: A systematic review

**Authors:** Lameck Mbangula Amugongo, Pietro Mascheroni, Steven Brooks, Stefan Doering, Jan Seidel. **Year:** 2025. **DOI:** [10.1371/journal.pdig.0000877](https://doi.org/10.1371/journal.pdig.0000877). [Official PLOS article, abstract, and full text](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000877).

**Abstract (paraphrased):** This systematic review surveys healthcare RAG studies, their datasets, retrieval/augmentation/generation methods, and evaluations. It reports Naive, Advanced, and Modular approaches, notes frequent use of proprietary models, and identifies gaps in standardized evaluation and ethics.

**Project/source evidence:** The DOI and article metadata match the official PLOS record. Its abstract states that external knowledge is used to ground LLM responses. The article's RAG workflow section describes document segmentation/indexing, retrieval by query similarity, and answer generation from retrieved context. Its Results/Discussion describe dense retrievers, pre/post-retrieval strategies, low context recall, irrelevant context, and resulting hallucination risks.

**Important source warning:** `dataset/papers/paper_002.pdf` and the processed `P002` chunks begin with a different work, *A RAG-Based Institutional Assistant*, rather than this PLOS review. The local PDF/chunk evidence must not be attributed to P002. Suggestions here rely on the official PLOS article linked above. Keep the local-PDF citation check pending until the project source mapping is repaired.

### P011 — A Survey of RAG-Reasoning Systems in Large Language Models

**Authors:** Yangning Li, Weizhi Zhang, Yuyao Yang, Wei-Chieh Huang, Yaozu Wu, Junyu Luo, Yuanchen Bei, Henry Peng Zou, Xiao Luo, Yusheng Zhao, Chunkit Chan, Yankai Chen, Zhongfen Deng, Yinghui Li, Hai-Tao Zheng, Dongyuan Li, Renhe Jiang, Ming Zhang, Yangqiu Song, Philip S. Yu. **Year:** 2025. **DOI:** [10.18653/v1/2025.findings-emnlp.648](https://doi.org/10.18653/v1/2025.findings-emnlp.648). [Official ACL Anthology record and abstract](https://aclanthology.org/2025.findings-emnlp.648/).

**Abstract (paraphrased):** The survey organizes work joining RAG with reasoning into reasoning-enhanced RAG, RAG-enhanced reasoning, and systems that interleave search with reasoning. It notes limits in retrieval adequacy, reasoning depth, and system adaptability, and outlines research directions.

**Project evidence:** The record appears in `dataset/processed/papers_metadata_verified.csv`; matching extracted text is in `dataset/processed/chunks_verified.csv`. `P011_P1_C1` contains the abstract and describes iterative search/reasoning; it also discusses retrieval adequacy and conflicting or mis-grounding evidence. The ACL landing page confirms the DOI and bibliographic record. The downloaded PDF has an alternate cover title (“Towards Agentic RAG with Deep Reasoning…”), while the ACL record supplies the indexed title; the DOI and article content match the ACL record.

**Catalog caution:** the project verified metadata author list differs from the official ACL author list (including “Yu-Sian Wu” in the catalog versus “Yaozu Wu” in the ACL record). Use the ACL record for the final citation.

### P012 — Long Context RAG Performance of Large Language Models

**Authors:** Quinn Leng, Jacob Portes, Sam Havens, Matei Zaharia, Michael Carbin. **Year:** 2024 preprint. **DOI:** [10.48550/arXiv.2411.03538](https://doi.org/10.48550/arxiv.2411.03538). [Official arXiv record and abstract](https://arxiv.org/abs/2411.03538).

**Abstract (paraphrased):** This study varies the retrieved context length across 20 LLMs and three domain datasets. It reports that additional retrieved documents can help, but accuracy is not consistently maintained by most models at very long contexts, and describes failure modes.

**Project evidence:** The project has a matching record and extracted text in `papers_metadata_verified.csv` and `chunks_verified.csv`. `P012_P1_C1` is the abstract and reports the varying context lengths, document-count finding, and long-context limitations. It is about context quantity/model behavior, not a survey of retriever algorithms.

## Per-question suggestions

### Q001 — How is retrieval-augmented generation described as addressing knowledge access limits in large language models?

| Candidate | Suggested grade | Why it may fit / why it may not | Evidence to inspect |
|---|---:|---|---|
| P003, RAG survey | 3 | Directly addresses stale or missing model knowledge and describes connecting generation to external databases. | Abstract, `P003_P1_C1`. |
| P002, healthcare systematic review | 2 | Its abstract directly discusses grounding responses with external knowledge, but the review is specifically about healthcare. Use the official article; the local P002 PDF is mismatched. | Official PLOS abstract; DOI verified. |
| P011, RAG-reasoning survey | 2 | States that RAG injects external knowledge to improve factuality; its main emphasis is reasoning rather than general knowledge-access limitations. | Abstract, `P011_P1_C1`. |

### Q002 — What components and stages are described in common retrieval-augmented generation architectures?

| Candidate | Suggested grade | Why it may fit / why it may not | Evidence to inspect |
|---|---:|---|---|
| P003, RAG survey | 3 | Directly organizes RAG around retrieval, generation, and augmentation and reviews common architecture families. | Abstract, `P003_P1_C1`; Advanced RAG, `P003_P3_C2`. |
| P002, healthcare systematic review | 3 | Directly describes indexing, retrieval, and generation, and names Naive, Advanced, and Modular RAG; healthcare scope is narrower than the question. | Official PLOS abstract and RAG workflow section. |
| P011, RAG-reasoning survey | 2 | Maps reasoning enhancements onto RAG stages and discusses search/reasoning system designs, but does not primarily survey the standard RAG component taxonomy. | Abstract, `P011_P1_C1`. |

### Q003 — How do the surveyed RAG architecture categories differ in when retrieval and generation occur?

| Candidate | Suggested grade | Why it may fit / why it may not | Evidence to inspect |
|---|---:|---|---|
| P003, RAG survey | 3 | Covers Naive/Advanced/Modular categories, pre/post-retrieval processing, and iterative retrieval; it may support architecture-stage differences, though the question's specific “when” wording should be checked against the full text. | `P003_P3_C2` and `P003_P10_C2`. |
| P002, healthcare systematic review | 2 | Explains a basic index→retrieve→generate flow and added pre/post-retrieval stages, but its category comparison is healthcare-specific. | Official PLOS RAG workflow and Advanced RAG sections. |
| P011, RAG-reasoning survey | 2 | Contrasts static retrieval-then-reasoning with iterative search/reasoning. Relevant to timing, but reasoning and retrieval are not exactly the question's retrieval-versus-generation distinction. | `P011_P1_C1`; verify against the full article before approval. |

### Q004 — What challenges are reported when grounding language-model responses in retrieved documents?

| Candidate | Suggested grade | Why it may fit / why it may not | Evidence to inspect |
|---|---:|---|---|
| P003, RAG survey | 3 | Directly covers hallucination, outdated knowledge, retrieval quality, and challenges in using retrieved context. | Abstract, `P003_P1_C1`; generation/augmentation challenges, `P003_P3_C1`. |
| P002, healthcare systematic review | 3 | Directly reports low context recall and irrelevant retrieved context as issues that can yield incomplete answers or hallucinations; findings are in a medical setting. | Official PLOS Results/Discussion. Do not use local P002 chunks. |
| P011, RAG-reasoning survey | 3 | Directly discusses inaccurate/inadequate retrieval and conflicting evidence mis-grounding reasoning. Its focus is complex reasoning systems. | Abstract/introduction, `P011_P1_C1`. |

### Q005 — Which retrieval approaches are reported for selecting evidence passages in RAG systems?

| Candidate | Suggested grade | Why it may fit / why it may not | Evidence to inspect |
|---|---:|---|---|
| P003, RAG survey | 3 | Directly surveys retrieval methods, including sparse/dense and hybrid search, plus reranking and iterative retrieval. | `P003_P5_C1`, `P003_P9_C1`, `P003_P10_C2`. |
| P002, healthcare systematic review | 3 | Directly summarizes dense passage retrievers and other retrieval/pre-retrieval strategies, although specific findings are healthcare-focused. | Official PLOS Results section on retrieval methods. Do not use local P002 chunks. |
| P011, RAG-reasoning survey | 2 | Includes methods that interleave search and reasoning, relevant to retrieval strategies but not a broad comparison of passage retrievers. | Abstract, `P011_P1_C1`. |
| P012, Long Context RAG study | 1 | Studies the amount of retrieved context and its effect on models; it does not primarily compare approaches for choosing evidence passages. Likely peripheral for this question. | Abstract, `P012_P1_C1`. |

## Source-integrity holds

- `P001` metadata refers to a Springer chapter titled *A Human-Centered AI Agent Framework with Large Language Models for Academic Research Tasks*, but `paper_001.pdf` begins with *A RAG-Based Institutional Assistant*. Its local extraction is not valid evidence for the metadata record. Do not judge this row until the file/record mapping is resolved.
- `P002` has a DOI that resolves to the genuine PLOS review, but `paper_002.pdf` and its processed chunks contain *A RAG-Based Institutional Assistant*. The suggestions use the PLOS landing page only; local full-text evidence and citation verification remain pending.
- These source mismatches mean current worksheet paper IDs cannot be assumed to identify their local PDFs. Check title/authors/DOI inside each source before approving any future judgments.

No additional candidate questions have been opened or annotated. No evaluation run, accuracy calculation, or system comparison was performed for this review batch.
