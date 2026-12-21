# Human review batch: Q006–Q010

**All 17 suggested relevance grades are PENDING HUMAN REVIEW.** This batch adds no ground-truth labels and does not alter the annotation worksheet. Use the accompanying CSV to APPROVE, REJECT, or REVISE each row and enter the final human judgment separately. No remaining questions beyond Q010 were reviewed.

Suggested-grade rubric: 3 = directly answers; 2 = substantively relevant but narrower or indirect; 1 = peripheral; 0 = not relevant. These are provisional discussion prompts only.

## Candidate source records

Abstracts below are paraphrased from official sources. DOI/title/authors were checked against each official repository or publisher record. Evidence references identify project chunks, except P002, which uses the PLOS article because no PLOS PDF is mapped locally.

### P016 — A RAG-Based Institutional Assistant

**Authors:** Gustavo Kuratomi, Paulo Pirozelli, Fabio G. Cozman, Sarajane M. Peres. **Year:** 2025 preprint. **DOI:** [10.48550/arXiv.2501.13880](https://doi.org/10.48550/arxiv.2501.13880). [Official arXiv record and abstract](https://arxiv.org/abs/2501.13880).

**Abstract (paraphrased):** The paper studies a RAG assistant for University of São Paulo documents, with separate retrieval and generation modules. It varies model choices, chunk size, and number of retrieved documents; reports retrieval Top-5 and answer scores; and finds that supplying correct chunks improves answer accuracy.

**Project evidence:** Corrected mapping is recorded as P016 in `papers_metadata.csv` and `chunks.csv`. `P016_P1_C1` contains the abstract and experimental variables. `P016_P6_C1` describes BM25 and embedding retrievers, chunk-size conditions (2K/4K/8K), and Top-1/Top-5 retrieval accuracy. The file `dataset/papers/paper_016.pdf` was checked against the official arXiv title and authors.

### P003 — Retrieval-Augmented Generation for Large Language Models: A Survey

**Authors:** Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang. **Year:** 2023 preprint. **DOI:** [10.48550/arXiv.2312.10997](https://doi.org/10.48550/arxiv.2312.10997). [Official arXiv record](https://arxiv.org/abs/2312.10997).

**Abstract (paraphrased):** Surveys RAG components and architecture families, and reviews methods, evaluation frameworks, challenges, and future directions.

**Project evidence:** Matching PDF and extracted text: `dataset/papers/paper_003.pdf`, `dataset/processed/chunks.csv`. `P003_P10_C1` covers reranking; `P003_P12_C1` covers retrieval-quality metrics including Hit Rate, MRR, and NDCG; `P003_P3_C2` discusses retrieval preprocessing; `P003_P10_C2` describes iterative retrieval.

### P011 — A Survey of RAG-Reasoning Systems in Large Language Models

**Authors:** Yangning Li, Weizhi Zhang, Yuyao Yang, Wei-Chieh Huang, Yaozu Wu, Junyu Luo, Yuanchen Bei, Henry Peng Zou, Xiao Luo, Yusheng Zhao, Chunkit Chan, Yankai Chen, Zhongfen Deng, Yinghui Li, Hai-Tao Zheng, Dongyuan Li, Renhe Jiang, Ming Zhang, Yangqiu Song, Philip S. Yu. **Year:** 2025. **DOI:** [10.18653/v1/2025.findings-emnlp.648](https://doi.org/10.18653/v1/2025.findings-emnlp.648). [Official ACL record](https://aclanthology.org/2025.findings-emnlp.648/).

**Abstract (paraphrased):** Surveys methods that combine retrieval and reasoning, including methods improving RAG stages and agentic methods that interleave search and reasoning. It discusses retrieval adequacy, reasoning depth, adaptability, and open research directions.

**Project evidence:** `dataset/processed/chunks_verified.csv`, `P011_P1_C1` and `P011_P1_C2`. Metadata now follows the ACL author list; the downloaded PDF retains an earlier display title. Both discrepancies are documented in `dataset/processed/source_mapping_audit.csv`.

### P012 — Long Context RAG Performance of Large Language Models

**Authors:** Quinn Leng, Jacob Portes, Sam Havens, Matei Zaharia, Michael Carbin. **Year:** 2024 preprint. **DOI:** [10.48550/arXiv.2411.03538](https://doi.org/10.48550/arxiv.2411.03538). [Official arXiv record](https://arxiv.org/abs/2411.03538).

**Abstract (paraphrased):** Evaluates RAG with different context lengths across 20 LLMs and three datasets. More retrieved documents may help, but only some models maintain accuracy at very long contexts; the study reports long-context failure modes.

**Project evidence:** `dataset/processed/chunks_verified.csv`, `P012_P1_C1` (abstract). It directly supports context-length comparisons, not general retrieval-metric or reranking claims.

### P002 — Retrieval augmented generation for large language models in healthcare: A systematic review

**Authors:** Lameck Mbangula Amugongo, Pietro Mascheroni, Steven Brooks, Stefan Doering, Jan Seidel. **Year:** 2025; published June 11, 2025 in *PLOS Digital Health* 4(6), e0000877. **DOI:** [10.1371/journal.pdig.0000877](https://doi.org/10.1371/journal.pdig.0000877). [Official PLOS record and full text](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000877).

**Abstract (paraphrased):** Systematically reviews healthcare RAG datasets, methods and evaluation. It discusses Naive/Advanced/Modular RAG and points to inconsistent evaluation and gaps in ethical consideration.

**Project/source evidence:** Use the official PLOS article, not a local chunk: the mismatched local PDF was removed from P002 and quarantined. The source correction and hashes are recorded in `dataset/processed/source_mapping_audit.csv`.

## Per-question review suggestions

### Q006 — How do chunk size and retrieved-document count affect a RAG system's evaluation?

| Candidate | Suggested grade | Rationale | Evidence |
|---|---:|---|---|
| P016, institutional assistant | 3 | Directly varies chunk size and retrieved-document count and reports retrieval and answer scores. | `P016_P1_C1`, `P016_P6_C1`. |
| P012, long-context study | 2 | Varies retrieved context/document quantity and evaluates performance, but not chunk size as the main variable. | `P012_P1_C1`. |
| P003, RAG survey | 2 | Surveys chunking/retrieval design and evaluation, but is less direct than the controlled P016 experiments. | `P003_P3_C2`, `P003_P12_C1`. |

### Q007 — What role do reranking or evidence-selection steps play in RAG pipelines?

| Candidate | Suggested grade | Rationale | Evidence |
|---|---:|---|---|
| P003, RAG survey | 3 | Directly discusses reranking as a post-retrieval step for reordering/filtering candidate passages. | `P003_P10_C1`. |
| P016, institutional assistant | 2 | Compares retrieval methods and top-k passage selection; it does not evaluate a separate CrossEncoder reranker. | `P016_P6_C1`. |
| P011, RAG-reasoning survey | 2 | Describes retrieval adequacy and dynamic/iterative search, relevant to evidence selection, but not primarily a reranking survey. | `P011_P1_C1`, `P011_P1_C2`. |
| P002, healthcare review | 2 | Reviews pre/post-retrieval strategies in healthcare; its scope is narrower. | Official PLOS Advanced RAG and retrieval-method sections. |

### Q008 — Which retrieval metrics or benchmarks are reported for evaluating RAG systems?

| Candidate | Suggested grade | Rationale | Evidence |
|---|---:|---|---|
| P003, RAG survey | 3 | Explicitly names retrieval metrics and surveys RAG evaluation frameworks/benchmarks. | `P003_P12_C1`. |
| P016, institutional assistant | 3 | Reports Top-1/Top-5 retrieval accuracy, retrieval baselines, and a university-document QA evaluation. | `P016_P6_C1`. |
| P012, long-context study | 2 | Evaluates multiple models and datasets under varied context lengths; relevance is broader RAG performance rather than retrieval-only metrics. | `P012_P1_C1`. |
| P002, healthcare review | 2 | Surveys evaluation frameworks and measures across healthcare RAG, but narrower than general RAG benchmarks. | Official PLOS abstract and evaluation sections. |

### Q009 — How does increasing the context length affect RAG performance across language models?

| Candidate | Suggested grade | Rationale | Evidence |
|---|---:|---|---|
| P012, long-context study | 3 | Directly varies context length across LLMs and reports performance and failure modes. | `P012_P1_C1`. |
| P016, institutional assistant | 2 | Studies the number of retrieved documents and chunk sizes, which affect supplied context, but does not compare long-context LLMs. | `P016_P1_C1`, `P016_P6_C1`. |
| P003, RAG survey | 2 | Discusses context use and RAG challenges broadly; not a direct multi-model context-length experiment. | `P003_P3_C1`, `P003_P12_C1`. |

### Q010 — What limitations are reported when a RAG task requires multi-step reasoning?

| Candidate | Suggested grade | Rationale | Evidence |
|---|---:|---|---|
| P011, RAG-reasoning survey | 3 | Directly centers RAG and multi-step reasoning limitations, retrieval adequacy, and static versus interleaved search/reasoning. | `P011_P1_C1`, `P011_P1_C2`. |
| P003, RAG survey | 2 | Discusses multi-hop tasks and iterative retrieval, but the survey covers RAG more broadly. | `P003_P10_C2`. |
| P002, healthcare review | 1 | May provide healthcare examples of complex tasks, but multi-step reasoning is not the main focus of the review. | Official PLOS abstract/full-text scope; review manually before assigning a grade. |

All entries remain pending. No final accuracy or system-comparison calculation was run.
