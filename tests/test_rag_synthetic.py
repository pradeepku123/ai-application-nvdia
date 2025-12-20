import pytest
import os
import json
import numpy as np
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevancy, answer_correctness, context_recall, context_precision
from src.rag_service import RAGService
from tests.utils import plot_benchmark_comparison
import pytest_html

def test_rag_evaluation(llm, embeddings, extras, logger):
    """
    Evaluates the RAG Service using Ragas metrics.
    """
    # 1. Initialize and Ingest
    rag_service = RAGService()
    
    # Point to valid data directory (project_root/data)
    # Start assumes running from project root or having correct path resolution
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    
    logger.info(f"Ingesting data from: {data_dir}")
    rag_service.ingest_data(data_dir)
    
    # 2. Load Evaluation Data
    test_data_path = os.path.join(os.path.dirname(__file__), "synthetic_data.json")
    if not os.path.exists(test_data_path):
        pytest.skip("Synthetic data not found. Run 'uv run python -m src.synthetic_data' first.")
        
    with open(test_data_path, "r") as f:
        test_items = json.load(f)
        
    questions = [i["question"] for i in test_items]
    ground_truths = [i["ground_truth"] for i in test_items]
    
    # 3. Query RAG System
    answers = [] # Generated answer strings
    retrieved_contexts = [] # List of lists of strings (page_content)
    
    logger.info(f"Querying RAG Service for {len(questions)} evaluation questions...")
    for q in questions:
        response = rag_service.query(q)
        
        # response should be {'result': str, 'source_documents': [Document]}
        if isinstance(response, str):
             # Fallback if internal error string returned
             answers.append(response)
             retrieved_contexts.append([])
        else:
            answers.append(response.get('result', ''))
            docs = response.get('source_documents', [])
            # Extract content from docs
            ctx = [d.page_content for d in docs]
            retrieved_contexts.append(ctx)
            
    # 4. Prepare Dataset for Ragas
    data = {
        'question': questions,
        'answer': answers,
        'contexts': retrieved_contexts,
        'ground_truth': ground_truths
    }
    
    dataset = Dataset.from_dict(data)
    
    # 5. Run Evaluation
    logger.info("Running Ragas Metrics...")
    results = evaluate(
        dataset=dataset,
        metrics=[answer_relevancy, answer_correctness, context_recall, context_precision],
        llm=llm,
        embeddings=embeddings
    )
    
    logger.info(f"RAG Evaluation Results: {results}")
    
    # 6. Generate Chart
    chart_path = "reports/synthetic_rag_performance_chart.png"
    plot_benchmark_comparison(results, output_path=chart_path, title="Synthetic RAG Evaluation Results")
    
    # Add to report
    if extras is not None:
        import base64
        try:
            with open(chart_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            html = f'<div style="margin-top: 20px;"><h3>Different Metrics Performance</h3><img src="data:image/png;base64,{encoded}" style="width: 800px; border: 1px solid #ccc;" /></div>'
            extras.append(pytest_html.extras.html(html))
        except Exception as e:
            logger.error(f"Failed to attach image to report: {e}")

    # 7. Check Thresholds
    # Context recall is critical for RAG
    recall = results["context_recall"]
    if isinstance(recall, (list, np.ndarray)):
        recall = recall[0]
    elif hasattr(recall, 'item'):
        recall = recall.item()
        
    correctness = results["answer_correctness"]
    if isinstance(correctness, (list, np.ndarray)):
        correctness = correctness[0]
    elif hasattr(correctness, 'item'):
        correctness = correctness.item()
        
    # Thresholds might need tuning depending on sample data quality
    assert recall > 0.5, f"Context Recall {recall} is below threshold 0.5"
    assert correctness > 0.5, f"Correctness {correctness} is below threshold 0.5"
