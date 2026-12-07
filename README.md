
# ResumeMatch Insight

### Semantic Resume–Job Matching Using Sentence Transformers and Cosine Similarity

## 1. Project Overview

ResumeMatch Insight is a Natural Language Processing (NLP)
project designed to identify semantic relationships between
candidate resumes and job descriptions.

The system uses a pretrained Sentence Transformer model to
generate contextual text embeddings and cosine similarity
to rank candidates against job requirements.

The backend is implemented on NVIDIA Jetson Orin using
GPU-accelerated PyTorch inference within a Docker-based
development environment.

## 2. Project Objectives

- Perform exploratory data analysis on resumes and job descriptions.
- Implement text preprocessing and token-based document chunking.
- Generate contextual embeddings using Sentence Transformers.
- Utilize NVIDIA Jetson GPU acceleration for embedding generation.
- Calculate semantic similarity between resumes and job descriptions.
- Rank candidates for individual job descriptions.
- Recommend relevant jobs for individual candidates.
- Evaluate ranking performance against dataset reference scores.
- Compare semantic ranking performance with a random baseline.

## 3. System Architecture

```mermaid
flowchart TD
    A[Resume Dataset] --> C[Data Preparation]
    B[Job Description Dataset] --> C
    C --> D[Text Preprocessing]
    D --> E[Tokenization and Chunking]
    E --> F[BGE Sentence Transformer]
    F --> G[GPU Embedding Generation]
    G --> H[768-Dimensional Embeddings]
    H --> I[Cosine Similarity Matrix]
    I --> J[Candidate Ranking]
    I --> K[Job Recommendation]
    J --> L[Performance Evaluation]
    K --> L
    L --> M[Evaluation Visualizations]
```

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| NVIDIA Jetson Orin | Edge computing platform |
| Docker | Containerized development |
| Python 3.10 | Backend programming |
| PyTorch | GPU-accelerated inference |
| CUDA | GPU computation |
| Sentence Transformers | Semantic embedding generation |
| Hugging Face Transformers | Model and tokenizer |
| NumPy | Vector operations |
| Pandas | Dataset processing |
| SciPy | Statistical evaluation |
| Scikit-learn | Ranking evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |

## 5. Dataset

The project uses the Job Resume Matching dataset available
on Hugging Face.

**Dataset source:**

https://huggingface.co/datasets/nonameee12233/job-resume-matching

### Original Dataset

| Dataset | Records |
|---|---:|
| Candidate resumes | 9,544 |
| Job descriptions | 1,167 |
| Reference matching pairs | 122,560 |

### Processed Dataset

| Dataset | Records |
|---|---:|
| Candidate resumes | 463 |
| Job descriptions | 50 |
| Reference matching pairs | 2,489 |
| Generated semantic matching pairs | 23,150 |

The processed dataset includes five professional categories:

- Information Technology
- Finance
- Human Resources
- Business Development
- Sales

A category-aware sampling strategy was used to create a
manageable dataset for experimentation on the Jetson platform.

Jobs were selected based on reference match coverage among
the sampled candidates.

The dataset's existing embeddings were excluded. All embeddings
used in this project were independently generated using the
selected BGE model.

## 6. Exploratory Data Analysis

Exploratory data analysis was performed to understand:

- Resume and job category distributions
- Reference match label distributions
- Resume and job description lengths
- Reference matching score distributions
- Relationships between matching score components
- Category-wise matching patterns
- Reference match coverage

### Resume Category Distribution

![Resume Categories](results/eda/01_resume_categories.png)

### Job Category Distribution

![Job Categories](results/eda/02_job_categories.png)

### Reference Match Labels

![Match Labels](results/eda/03_match_labels.png)

### Category Matching Heatmap

![Category Heatmap](results/eda/08_category_match_heatmap.png)

## 7. Text Preprocessing

The preprocessing pipeline performs whitespace normalization,
tokenization and document chunking.

The selected embedding model supports a maximum input length
of 512 tokens, including special tokens.

Long documents are divided into overlapping chunks to reduce
information loss caused by input truncation.

| Parameter | Configuration |
|---|---|
| Maximum input length | 512 tokens |
| Maximum content length | 510 tokens |
| Chunk overlap | 50 tokens |

### Preprocessing Results

| Document Type | Documents | Generated Chunks |
|---|---:|---:|
| Resumes | 463 | 468 |
| Job descriptions | 50 | 74 |
| Total | 513 | 542 |

The preprocessing pipeline was validated to ensure that all
generated chunks remained within the model's input limit.

## 8. Semantic Embedding Model

The project uses the pretrained model:

**BAAI/bge-base-en-v1.5**

Model source:

https://huggingface.co/BAAI/bge-base-en-v1.5

| Parameter | Configuration |
|---|---|
| Model architecture | BERT-based Sentence Transformer |
| Embedding dimensions | 768 |
| Maximum sequence length | 512 |
| Inference device | NVIDIA Jetson GPU |
| Batch size | 8 |
| Embedding normalization | L2 normalization |
| Training approach | Pretrained inference |

Each document is represented using a normalized
768-dimensional embedding.

For documents containing multiple chunks, chunk embeddings
are averaged and normalized to produce a single document
representation.

### Generated Embeddings

| Embedding Type | Matrix Shape |
|---|---|
| Resume embeddings | (463, 768) |
| Job embeddings | (50, 768) |
| Similarity matrix | (463, 50) |

All generated embeddings were validated for dimensionality,
finite values, normalization and metadata alignment.

## 9. Semantic Matching and Ranking

Cosine similarity is used to measure semantic agreement
between resume embeddings and job description embeddings.

For normalized embeddings, cosine similarity is calculated
using their dot product.

The backend generates 23,150 resume-job similarity scores.

Two ranking approaches are implemented:

### Candidate Ranking

Ranks available candidates for each job description.

### Job Recommendation

Ranks available job descriptions for each candidate.

The backend generates:

- Top 10 candidates per job
- Top 5 jobs per candidate
- Complete semantic similarity matrix
- Bidirectional ranking results

## 10. Model Evaluation

The generated similarity scores were evaluated against
2,489 available reference matching pairs covering
420 candidates and 50 jobs.

The evaluation uses:

- Pearson correlation
- Spearman rank correlation
- Kendall Tau correlation
- Normalized Discounted Cumulative Gain (NDCG)
- Random ranking baseline
- Category-wise performance analysis
- Reference label-strength analysis

### Correlation Results

| Reference Score | Pearson | Spearman | Kendall |
|---|---:|---:|---:|
| Semantic score | 0.5052 | 0.5126 | 0.3548 |
| Final score | 0.1880 | 0.1911 | 0.1284 |
| Position score | 0.2173 | 0.2763 | 0.1845 |
| Raw score | 0.2074 | 0.2125 | 0.1424 |
| Skill score | -0.1180 | -0.1946 | -0.1366 |
| Category score | -0.0260 | -0.0274 | -0.0224 |
| Experience score | -0.0013 | 0.0130 | 0.0098 |
| Education score | 0.0998 | 0.1066 | 0.0864 |

![Semantic Score Agreement](results/evaluation/plots/02_semantic_score_agreement.png)

![Correlation Heatmap](results/evaluation/plots/03_correlation_heatmap.png)

### Ranking Performance

| Metric | BGE Model | Random Baseline |
|---|---:|---:|
| NDCG@5 | 0.6994 | 0.5724 |
| NDCG@10 | 0.7372 | 0.6318 |

The model outperformed the average random ranking baseline
for 42 of 50 jobs at NDCG@5 and 43 of 50 jobs at NDCG@10.

The random baseline was calculated using 100 randomized
rankings per job with a fixed random seed.

Reference final scores were shifted by their minimum value
within each job to represent relative relevance for NDCG.

![Ranking Performance](results/evaluation/plots/04_ndcg_baseline_comparison.png)

### Category-wise Performance

| Category | Mean Job Spearman | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|
| Human Resources | 0.5057 | 0.8168 | 0.8095 |
| Information Technology | 0.3900 | 0.7445 | 0.8579 |
| Business Development | 0.3374 | 0.7201 | 0.7316 |
| Sales | 0.2172 | 0.6974 | 0.7124 |
| Finance | 0.1646 | 0.5182 | 0.5744 |

![Category Performance](results/evaluation/plots/06_category_ranking_performance.png)

### Label-Strength Analysis

| Reference Label | Pairs | Mean Cosine Similarity |
|---|---:|---:|
| Weak positive | 570 | 0.6456 |
| Medium positive | 1,794 | 0.6633 |
| Strong positive | 125 | 0.6601 |

![Label Strength](results/evaluation/plots/05_label_strength_boxplot.png)

## 11. Backend Implementation

The backend is organized into modular Python scripts.

| Script | Function |
|---|---|
| inspect_dataset.py | Dataset structure inspection |
| analyze_dataset.py | Exploratory data analysis |
| check_match_coverage.py | Reference match coverage |
| eda_visualizations.py | EDA graph generation |
| prepare_dataset.py | Dataset sampling and preparation |
| analyze_tokens.py | Token length analysis |
| text_preprocessing.py | Text cleaning and chunking |
| test_preprocessing.py | Preprocessing validation |
| test_embedding_full.py | Embedding model verification |
| generate_embeddings.py | GPU embedding generation |
| semantic_matching.py | Similarity calculation and ranking |
| prepare_evaluation.py | Evaluation dataset preparation |
| evaluate_matching.py | Statistical and ranking evaluation |
| evaluation_visualizations.py | Evaluation graph generation |

## 12. Repository Structure

```text
ResumeMatch-Insight/
├── scripts/
│   ├── inspect_dataset.py
│   ├── analyze_dataset.py
│   ├── check_match_coverage.py
│   ├── eda_visualizations.py
│   ├── prepare_dataset.py
│   ├── analyze_tokens.py
│   ├── text_preprocessing.py
│   ├── test_preprocessing.py
│   ├── test_embedding_full.py
│   ├── generate_embeddings.py
│   ├── semantic_matching.py
│   ├── prepare_evaluation.py
│   ├── evaluate_matching.py
│   └── evaluation_visualizations.py
├── results/
│   ├── eda/
│   └── evaluation/
│       └── plots/
├── requirements.txt
├── .gitignore
└── README.md
```

## 13. Backend Execution

The backend was developed inside a Docker container on
NVIDIA Jetson Orin using Python 3.10 and CUDA-enabled PyTorch.

Install the required Python dependencies in a compatible
Jetson environment using requirements.txt.

PyTorch must be installed using a compatible NVIDIA Jetson
build rather than a generic CPU-only package.

Download the dataset from its original source and place
the following files inside data/raw/:

- cv.csv
- job.csv
- matches.csv

The BGE model must be downloaded into the local models/cache
directory before running scripts that use offline model loading.

Run all commands from the project root.

### Dataset Analysis

```bash
python scripts/inspect_dataset.py
python scripts/analyze_dataset.py
python scripts/check_match_coverage.py
python scripts/eda_visualizations.py
```

### Data Preparation

```bash
python scripts/prepare_dataset.py
python scripts/analyze_tokens.py
python scripts/test_preprocessing.py
```

### Embedding Generation

```bash
python scripts/test_embedding_full.py
python scripts/generate_embeddings.py
```

### Semantic Matching

```bash
python scripts/semantic_matching.py
```

### Model Evaluation

```bash
python scripts/prepare_evaluation.py
python scripts/evaluate_matching.py
python scripts/evaluation_visualizations.py
```

## 14. Technical Challenges

During development, native memory corruption errors were
encountered during PyTorch and Sentence Transformer execution
in the Jetson environment.

The issue was investigated through CPU and GPU execution
tests, dependency inspection and CUDA library path analysis.

Stable execution was achieved by configuring the Conda
environment to use the following CUDA library path:

```bash
conda env config vars set LD_LIBRARY_PATH=/usr/local/cuda/lib64 -n yolo_gpu
```

Successful GPU inference and embedding generation were
subsequently verified.

The precise conflicting native library was not conclusively
identified.

## 15. Limitations

- Reference matching scores are not independently verified
  human relevance judgments.
- Reference pairs cover approximately 10.75% of all generated
  resume-job combinations.
- Unlabeled pairs are excluded from evaluation rather than
  treated as negative matches.
- Evaluation coverage differs across professional categories.
- Semantic similarity does not explicitly verify individual
  skills, qualifications or years of experience.
- Medium and strong positive matches are not consistently
  separated by cosine similarity.
- The model has not been fine-tuned on the dataset.
- The system is intended for research and demonstration,
  not autonomous hiring decisions.

## 16. Current Implementation Status

### Completed

- Dataset analysis and preprocessing
- GPU-accelerated semantic embedding generation
- Cosine similarity calculation
- Candidate ranking and job recommendation
- Statistical and ranking evaluation
- EDA and evaluation visualization generation

### Pending Components

- UMAP embedding visualization
- Streamlit user interface
- Integrated inference interface for new user-provided documents

## 17. Data and Model Availability

Raw datasets, processed resumes, individual matching outputs,
generated embeddings and pretrained model weights are excluded
from this repository.

The original dataset and pretrained model can be obtained
from their respective Hugging Face repositories, subject
to their applicable terms and licenses.

## 18. Conclusion

ResumeMatch Insight demonstrates the implementation of
a semantic resume-job matching pipeline on NVIDIA Jetson Orin.

The pretrained BGE model achieved moderate agreement with
reference semantic scores and outperformed random ranking
across most evaluated jobs.

The results demonstrate the usefulness of contextual
embeddings for semantic retrieval while highlighting
the limitations of relying exclusively on semantic similarity
for comprehensive candidate assessment.

## Author

**Siva Ram Potluri**

University of Maryland, Baltimore County

Master of Professional Studies in Data Science
