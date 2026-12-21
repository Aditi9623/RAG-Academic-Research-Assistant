# 10-Query End-to-End Smoke Check (2026-12-19)

Corpus: `10` verified papers, `616` chunks (`FAISS ntotal=616`).

Qwen-routed queries attempted: **4** | Accepted by exact-source guard: **0** | Extractive fallback used: **4**.

| ID | Category | Origin | Papers Cited | Ev # | Latency (s) | Citation Screening |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| Q01 | DEFINITION | Extractive by design | P003,P018 | 3 | 11.32 | valid=3/3, flagged=0, missing=0, lex=1/1 |
| Q02 | HOW | Fallback (Qwen rejected/unavail) | P003,P008,P013,P017 | 8 | 436.85 | valid=6/6, flagged=0, missing=0, lex=3/6 |
| Q03 | LIMITATION | Extractive by design | P003,P011,P017 | 5 | 12.16 | valid=5/5, flagged=0, missing=0, lex=4/5 |
| Q04 | RESEARCH_GAP | Extractive by design | P003 | 10 | 16.88 | valid=4/4, flagged=0, missing=1, lex=1/5 |
| Q05 | EVALUATION | Extractive by design | P003,P013 | 6 | 28.27 | valid=6/6, flagged=0, missing=0, lex=4/6 |
| Q06 | LONG_CONTEXT | Extractive by design | P003,P012 | 6 | 15.11 | valid=6/6, flagged=0, missing=0, lex=3/6 |
| Q07 | COMPARISON | Fallback (Qwen rejected/unavail) | P003 | 3 | 270.09 | valid=3/3, flagged=0, missing=0, lex=1/3 |
| Q08 | EVALUATION | Extractive by design | P003,P013 | 6 | 31.10 | valid=6/6, flagged=0, missing=0, lex=4/6 |
| Q09 | TECHNIQUE | Fallback (Qwen rejected/unavail) | P016,P017 | 6 | 446.19 | valid=6/6, flagged=0, missing=0, lex=3/6 |
| Q10 | GENERAL | Fallback (Qwen rejected/unavail) | P014 | 3 | 242.87 | valid=3/3, flagged=0, missing=0, lex=1/3 |

> Scope note: Citation screening verifies metadata alignment and token overlap only; it does not establish semantic entailment (NLI).

## Per-Query Details

### Q01 (DEFINITION) ? What is Retrieval-Augmented Generation?

- **Origin:** Evidence-only extraction by design for this question category; Qwen not used
- **Latency:** 11.32 s
- **Evidence items:** 3 | **Papers:** P003, P018
- **Top chunks:** P003:p1:P003_P1_C1, P003:p1:P003_P1_C1, P018:p21:P018_P21_C1
- **Citation validator (lexical/metadata screening only):** valid=3/3, flagged=0, missing=0, lex=1/1

```text
Retrieval-Augmented Generation (RAG) has emerged as a promising solution by incorporating knowledge from external databases. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 1; Authors: Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang; Year: 2023; Chunk ID: P003_P1_C1; DOI: https://doi.org/10.48550/arxiv.2312.10997; URL: http://arxiv.org/abs/2312.10997] To overcome challenges, Retrieval-Augmented Generation (RAG) enhances LLMs by retrieving relevant document chunks from external knowledge base through semantic similarity calculation. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 1; Authors: Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang; Year: 2023; Chunk ID:
```

### Q02 (HOW) ? How does Retrieval-Augmented Generation retrieve documents and generate answers?

- **Origin:** Cited-evidence fallback; Qwen was unavailable or its output failed the source check
- **Latency:** 436.85 s
- **Evidence items:** 8 | **Papers:** P003, P008, P013, P017
- **Top chunks:** P003:p3:P003_P3_C1, P003:p3:P003_P3_C1, P008:p2:P008_P2_C2, P003:p9:P003_P9_C1, P013:p11:P013_P11_C1, P008:p2:P008_P2_C2
- **Citation validator (lexical/metadata screening only):** valid=6/6, flagged=0, missing=0, lex=3/6

```text
Evidence fallback (Qwen output not verified against the selected passages):
The selected evidence supports the following statements:

- The Naive RAG follows a traditional process that includes indexing, retrieval, and generation, which is also characterized as a “Retrieve-Read” framework. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 3; Authors: Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang; Year: 2023; Chunk ID: P003_P3_C1; DOI: https://doi.org/10.48550/arxiv.2312.10997; URL: http://arxiv.org/abs/2312.10997]

- This step is crucial for enabling efficient similarity searches in the subsequent retrieval phase. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 3; Authors: Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Ji
```

### Q03 (LIMITATION) ? What are the limitations of Retrieval-Augmented Generation?

- **Origin:** Evidence-only extraction by design for this question category; Qwen not used
- **Latency:** 12.16 s
- **Evidence items:** 5 | **Papers:** P003, P011, P017
- **Top chunks:** P011:p1:P011_P1_C2, P017:p8:P017_P8_C1, P003:p10:P003_P10_C3, P017:p23:P017_P23_C3, P017:p23:P017_P23_C3
- **Citation validator (lexical/metadata screening only):** valid=5/5, flagged=0, missing=0, lex=4/5

```text
The retrieved academic literature reports the following limitations or challenges:

- Several inherent limitations persist: (1) Retrieval Adequacy and Accuracy cannot be guaranteed; Pre-retrieved knowledge may fail to align with the actual knowledge needs that emerge during reasoning, especially in complex tasks (Zheng et al., 2025; Li et al., 2025d). [Source: A Survey of RAG-Reasoning Systems in Large Language Models; Paper ID: P011; Page: 1; Authors: Yangning Li, Weizhi Zhang, Yuyao Yang, Wei-Chieh Huang, Yaozu Wu, Junyu Luo, Yuanchen Bei, Henry Peng Zou, Xiao Luo, Yusheng Zhao, Chunkit Chan, Yankai Chen, Zhongfen Deng, Yinghui Li, Hai-Tao Zheng, Dongyuan Li, Renhe Jiang, Ming Zhang, Yangqiu Song, Philip S. Yu; Year: 2025; Chunk ID: P011_P1_C2; DOI: https://doi.org/10.18653/v1/2025.findings-emnlp.648; URL: https://aclanthology.org/2025.findings-emnlp.648/]

- Second, documents typicall
```

### Q04 (RESEARCH_GAP) ? What research gaps and future research directions are identified in Retrieval-Augmented Generation literature?

- **Origin:** Evidence-only extraction by design for this question category; Qwen not used
- **Latency:** 16.88 s
- **Evidence items:** 10 | **Papers:** P003
- **Top chunks:** P003:p1:P003_P1_C2, P003:p1:P003_P1_C2, P003:p14:P003_P14_C2, P003:p14:P003_P14_C2, P003:p14:P003_P14_C2, P003:p14:P003_P14_C2
- **Citation validator (lexical/metadata screening only):** valid=4/4, flagged=0, missing=1, lex=1/5

```text
Author-stated research gaps:
- The surveyed RAG literature had grown rapidly without a systematic synthesis of its broader trajectory. RAG research emphasized methods more than analysis and synthesis of how to evaluate RAG. [1]

Author-stated challenges and open technical questions (not necessarily explicit research gaps):
- Noise or contradictory retrieved information can reduce RAG output quality. The authors identify improved resistance to adversarial or counterfactual inputs as an active robustness concern. The optimal way to combine RAG with fine-tuning—sequentially, alternately, or through joint training—remains an open technical question. [2]
- Whether language-model scaling laws apply to RAG remains uncertain. The passage also reports that RAG model parameter counts lag behind those of language models. Production RAG still needs more efficient retrieval. Improving document recall
```

### Q05 (EVALUATION) ? What methods and metrics are used to evaluate RAG systems?

- **Origin:** Evidence-only extraction by design for this question category; Qwen not used
- **Latency:** 28.27 s
- **Evidence items:** 6 | **Papers:** P003, P013
- **Top chunks:** P003:p12:P003_P12_C2, P013:p33:P013_P33_C1, P013:p36:P013_P36_C1, P003:p12:P003_P12_C2, P013:p39:P013_P39_C2, P003:p12:P003_P12_C2
- **Citation validator (lexical/metadata screening only):** valid=6/6, flagged=0, missing=0, lex=4/6

```text
The selected evidence describes these evaluation methods and measures:

- Context Relevance evaluates the precision and specificity of the retrieved context, ensuring relevance and minimizing processing costs associated with extraneous content. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 12; Authors: Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang; Year: 2023; Chunk ID: P003_P12_C2; DOI: https://doi.org/10.48550/arxiv.2312.10997; URL: http://arxiv.org/abs/2312.10997]

- • Answer Generation Quality (Automated): ROUGE, BLEU, RAGAs (Faithfulness, Answer Relevance, Context Precision). [Source: Intelligent Academic Assistant: An Agentic RAG Framework for QA from Notes and Syllabi; Paper ID: P013; Page: 33; Authors: Yash Anil Vaykar -, MADHAVI CHAUDAHRI -; Year: 2025; Chunk I
```

### Q06 (LONG_CONTEXT) ? What are the challenges and future research opportunities of combining RAG with long-context language models?

- **Origin:** Evidence-only extraction by design for this question category; Qwen not used
- **Latency:** 15.11 s
- **Evidence items:** 6 | **Papers:** P003, P012
- **Top chunks:** P003:p14:P003_P14_C2, P003:p14:P003_P14_C1, P012:p2:P012_P2_C1, P012:p2:P012_P2_C1, P012:p2:P012_P2_C1, P012:p2:P012_P2_C1
- **Citation validator (lexical/metadata screening only):** valid=6/6, flagged=0, missing=0, lex=3/6

```text
The selected evidence describes these RAG and long-context trade-offs and future directions:

- Conversely, the expansion of context provides new opportunities for the development of RAG, enabling it to address more complex problems and integrative or summary questions that require reading a large amount of material to answer. Developing new RAG methods in the context of super-long contexts is one of the future research trends. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 14; Authors: Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang; Year: 2023; Chunk ID: P003_P14_C2; DOI: https://doi.org/10.48550/arxiv.2312.10997; URL: http://arxiv.org/abs/2312.10997]

- On the other hand, RAG-based generation can quickly locate the original references for LLMs to help users verify the g
```

### Q07 (COMPARISON) ? What is the difference between sparse retrieval and dense retrieval in Retrieval-Augmented Generation?

- **Origin:** Cited-evidence fallback; Qwen was unavailable or its output failed the source check
- **Latency:** 270.09 s
- **Evidence items:** 3 | **Papers:** P003
- **Top chunks:** P003:p9:P003_P9_C2, P003:p9:P003_P9_C2, P003:p9:P003_P9_C2
- **Citation validator (lexical/metadata screening only):** valid=3/3, flagged=0, missing=0, lex=1/3

```text
Evidence fallback (Qwen output not verified against the selected passages):
The selected evidence supports the following statements:

- Mix/hybrid Retrieval: Sparse and dense embedding approaches capture different relevance features and can benefit from each other by leveraging complementary relevance information. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 9; Authors: Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang; Year: 2023; Chunk ID: P003_P9_C2; DOI: https://doi.org/10.48550/arxiv.2312.10997; URL: http://arxiv.org/abs/2312.10997]

- For instance, sparse retrieval models can be used to provide initial search results for training dense retrieval models. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 9; Authors: Yunf
```

### Q08 (EVALUATION) ? Which datasets and benchmarks are used to evaluate RAG or LLM hallucination?

- **Origin:** Evidence-only extraction by design for this question category; Qwen not used
- **Latency:** 31.10 s
- **Evidence items:** 6 | **Papers:** P003, P013
- **Top chunks:** P003:p12:P003_P12_C2, P013:p33:P013_P33_C1, P013:p36:P013_P36_C1, P003:p12:P003_P12_C2, P013:p39:P013_P39_C2, P003:p12:P003_P12_C2
- **Citation validator (lexical/metadata screening only):** valid=6/6, flagged=0, missing=0, lex=4/6

```text
The selected evidence describes these evaluation methods and measures:

- Context Relevance evaluates the precision and specificity of the retrieved context, ensuring relevance and minimizing processing costs associated with extraneous content. [Source: Retrieval-Augmented Generation for Large Language Models: A Survey; Paper ID: P003; Page: 12; Authors: Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang; Year: 2023; Chunk ID: P003_P12_C2; DOI: https://doi.org/10.48550/arxiv.2312.10997; URL: http://arxiv.org/abs/2312.10997]

- • Answer Generation Quality (Automated): ROUGE, BLEU, RAGAs (Faithfulness, Answer Relevance, Context Precision). [Source: Intelligent Academic Assistant: An Agentic RAG Framework for QA from Notes and Syllabi; Paper ID: P013; Page: 33; Authors: Yash Anil Vaykar -, MADHAVI CHAUDAHRI -; Year: 2025; Chunk I
```

### Q09 (TECHNIQUE) ? Which retrieval techniques and reranking approaches are reported in the papers?

- **Origin:** Cited-evidence fallback; Qwen was unavailable or its output failed the source check
- **Latency:** 446.19 s
- **Evidence items:** 6 | **Papers:** P016, P017
- **Top chunks:** P017:p1:P017_P1_C2, P017:p1:P017_P1_C2, P017:p12:P017_P12_C1, P016:p3:P016_P3_C1, P016:p3:P016_P3_C1, P016:p3:P016_P3_C1
- **Citation validator (lexical/metadata screening only):** valid=6/6, flagged=0, missing=0, lex=3/6

```text
Evidence fallback (Qwen output not verified against the selected passages):
The selected evidence supports the following statements:

- As an upstream technique, query reformulation is designed to refine user queries so that they are more effective at retrieving relevant documents. [Source: Large Language Models for Information Retrieval: A Survey; Paper ID: P017; Page: 1; Authors: Yutao Zhu, Huaying Yuan, Shuting Wang, Jiongnan Liu, Wenhan Liu, Chenlong Deng, Haonan Chen, Zheng Liu, Zhicheng Dou, Ji-Rong Wen; Year: 2023; Chunk ID: P017_P1_C2; DOI: https://doi.org/10.48550/arXiv.2308.07107; URL: https://arxiv.org/abs/2308.07107]

- With the recent surge in the popularity of conversational search, this technique has received increasing attention. [Source: Large Language Models for Information Retrieval: A Survey; Paper ID: P017; Page: 1; Authors: Yutao Zhu, Huaying Yuan, Shuting Wang, Jio
```

### Q10 (GENERAL) ? Explain applications of RAG and LLMs in academic research or education.

- **Origin:** Cited-evidence fallback; Qwen was unavailable or its output failed the source check
- **Latency:** 242.87 s
- **Evidence items:** 3 | **Papers:** P014
- **Top chunks:** P014:p3:P014_P3_C1, P014:p3:P014_P3_C1, P014:p3:P014_P3_C1
- **Citation validator (lexical/metadata screening only):** valid=3/3, flagged=0, missing=0, lex=1/3

```text
Evidence fallback (Qwen output not verified against the selected passages):
The selected evidence supports the following statements:

- USING A RAG-ENHANCED LARGE LANGUAGE MODEL IN A VIRTUAL TEACHING ASSISTANT ROLE… 5 HUNGARIAN STATISTICAL REVIEW, VOLUME 7, NUMBER 2, PP. [Source: Using a RAG-enhanced large language model in a virtual teaching assistant role: Experiences from a pilot project in statistics education; Paper ID: P014; Page: 3; Authors: Renáta Németh, Annamária Tátrai, Miklós Szabó, Árpád Tamási; Year: 2024; Chunk ID: P014_P3_C1; DOI: https://doi.org/10.35618/hsr2024.02.en003]

- DOI: 10.35618/HSR2024.02.en003 outstandingly, particularly in the field of analysis and synthesis of natural language and speech (Kubli–Saboo, 2022). [Source: Using a RAG-enhanced large language model in a virtual teaching assistant role: Experiences from a pilot project in statistics education; Pape
```
