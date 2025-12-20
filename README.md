# Nvidia AI RAG Application

This project is a powerful Python-based **Retrieval-Augmented Generation (RAG)** system that leverages **NVIDIA's AI Endpoints** for state-of-the-art inference and embeddings. I leverages **Langchain**, **FAISS**, and **Ragas** to build a robust, testable, and high-performance QA pipeline.

## Features

- **Advanced LLM**: Integrates with **Meta Llama 3.1 405B** (via NVIDIA API) for high-quality reasoning.
- **RAG Architecture**:
  - **Ingestion**: Supports PDF and Text file ingestion from a local `data/` directory.
  - **Embeddings**: Uses **NVIDIA's NV-EmbedQA-E5-v5** model for superior semantic search.
  - **Vector Store**: High-performance local vector search using **FAISS**.
- **AI Evaluation**: Comprehensive evaluation pipeline using **Ragas** to measure:
  - Answer Relevancy
  - Answer Correctness
  - Context Recall
  - Context Precision
- **Visual Reporting**: Generates HTML test reports with **embedded performance charts** validating model quality against benchmarks.
- **Modern Tooling**: Built with **uv** for fast package management and **Pytest** for testing.

## Prerequisites

- **Python 3.12+**
- **uv**: [Install uv](https://github.com/astral-sh/uv).
- **NVIDIA API Key**: You need an API key from the NVIDIA Developer program.

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone <repository_url>
   cd ai-application-nvdia
   ```

2. **Initialize Environment**
   ```bash
   uv sync
   ```

3. **Configure Environment Variables**
   Create a `.env` file from the example:
   ```bash
   cp .env.example .env
   ```
   Add your API key:
   ```ini
   NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   ```

## Usage

### 1. Add Data
Place your documents (PDFs, TXT files) in the `data/` directory.
```bash
mkdir -p data
# Copy your files here
cp ~/my_docs/policy.pdf data/
```

### 2. Run the Application
The `main.py` script will ingest documents from `data/`, create the vector index, and run a sample query.
```bash
uv run main.py
```

## Testing & Evaluation

We use **Ragas** to scientifically evaluate the RAG pipeline's performance.

### Run All Tests
```bash
uv run pytest
```

### Run RAG Evaluation Specific Tests
This test suite ingests sample data, queries the model, calculates Ragas metrics, and generates a performance chart.
```bash
uv run pytest tests/test_rag.py
```

### Synthetic Data Generation
You can automatically generate test cases from your own documents using the Ragas Testset Generator:
```bash
uv run python -m src.synthetic_data
```
This produces `tests/synthetic_data.json`. You can then run evaluation on this synthetic set:
```bash
uv run pytest tests/test_rag_synthetic.py
```


### Test Reports
A detailed HTML report is generated at `reports/test_report.html`. This report includes:
- Pass/Fail status for tests.
- **Embedded Performance Chart**: A visual comparison of your RAG system's metrics against target benchmarks.

## Project Structure

```
├── src/
│   ├── rag_service.py      # Main RAG logic (Ingestion, Retrieval, Generation)
│   ├── config.py           # Configuration (Model names, API keys)
│   └── ai_service.py       # (Legacy) Direct Chat logic
├── tests/
│   ├── test_rag.py         # Ragas evaluation tests
│   ├── rag_test_data.json  # Ground truth data for evaluation
│   ├── utils.py            # Chart generation utilities
│   └── conftest.py         # Pytest fixtures
├── data/                   # Directory for RAG documents
├── reports/                # HTML reports and performance charts
├── main.py                 # Application entry point
├── pyproject.toml          # Project dependencies
└── README.md
```
