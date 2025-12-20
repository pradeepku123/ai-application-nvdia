# Nvidia AI Application

This project is a Python-based CLI application that integrates with NVIDIA's **Nemotron-3** LLM. It features a modern project structure, automated testing with Ragas for AI response evaluation, and comprehensive HTML reporting.

## Features

- **NVIDIA Link**: Seamless integration with `nvidia/nemotron-3-nano-30b-a3b` via OpenAI-compatible API.
- **Streaming Responses**: Real-time text generation in the console.
- **Robust Architecture**: Separation of concerns with a dedicated `src/` service layer.
- **AI Evaluation**: Integrated **Ragas** pipeline to test "Answer Relevancy" using local embeddings (`all-MiniLM-L6-v2`).
- **Test Reporting**: Automated generation of detailed HTML test reports.
- **Dependency Management**: Powered by **uv** for fast, reliable package management.

## Prerequisites

- **Python 3.12+**
- **uv**: The robust Python package manager. [Install uv](https://github.com/astral-sh/uv).
- **NVIDIA API Key**: You need an API key from the NVIDIA Developer program.

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone <repository_url>
   cd ai-application-nvdia
   ```

2. **Initialize Environment**
   `uv` will handle virtual environment creation and dependency installation automatically when you run commands. You can explicitly sync if desired:
   ```bash
   uv sync
   ```

3. **Configure Environment Variables**
   Create a `.env` file in the root directory:
   ```bash
   cp .env.example .env  # If example exists, otherwise create manually
   ```
   Add your API key:
   ```ini
   NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   ```

## Usage

To run the main chat application:

```bash
uv run main.py
```

This will trigger the `AIService` to send a default prompt ("what can i do") to the model and stream the response to your terminal.

## Testing & Evaluation

This project uses **AppTest** (via `pytest`) and **Ragas** to ensure model quality.

### Run Tests
```bash
uv run pytest
```

### RAG Evaluation
To specifically test the RAG pipeline with Ragas metrics (Relevancy, Correctness, Recall, Precision):
```bash
uv run pytest tests/test_rag.py
```


### Test Reports
After running tests, a self-contained HTML report is generated at:
```
reports/test_report.html
```
Open this file in your browser to view detailed test results, including Ragas evaluation scores.

## Project Structure

```
├── src/
│   ├── ai_service.py       # Core logic for NVIDIA API interaction
│   └── config.py           # Configuration and environment validation
├── tests/
│   ├── conftest.py         # Pytest fixtures (LLM, Embeddings setup)
│   └── test_chat.py        # Functional and Ragas evaluation tests
├── reports/                # Generated test reports
├── main.py                 # Application entry point
├── pyproject.toml          # Project dependencies and configs
└── README.md
```
