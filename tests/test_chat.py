import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import json
from ragas import evaluate
from ragas.metrics import answer_relevancy, answer_correctness, context_recall, context_precision
from datasets import Dataset
from src.ai_service import AIService

def plot_benchmark_comparison(results, output_path="reports/performance_chart.png"):
    metrics = ["answer_relevancy", "answer_correctness", "context_recall", "context_precision"]
    labels = ["Relevancy", "Correctness", "Recall", "Precision"]
    
    scores = []
    for m in metrics:
        try:
            val = results[m]
        except KeyError:
            val = 0.0

        try:
            val_arr = np.atleast_1d(val)
            val_scalar = val_arr[0]
            if np.isnan(val_scalar):
                val_scalar = 0.0
            scores.append(float(val_scalar))
        except Exception:
            scores.append(0.0)
            
    benchmarks = [0.85, 0.85, 0.85, 0.85] # Higher Standards for Multi-Domain
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, scores, width, label='Nvidia Model', color='#76b900') # Nvidia Green
    rects2 = ax.bar(x + width/2, benchmarks, width, label='Target Benchmark', color='gray', alpha=0.5)
    
    ax.set_ylabel('Score (0-1)')
    ax.set_title('Evaluation on Multi-Domain Dataset')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='lower right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), 
                        textcoords="offset points",
                        ha='center', va='bottom')
                        
    autolabel(rects1)
    autolabel(rects2)
    
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"\nPerformance Chart saved to: {os.path.abspath(output_path)}")

def test_smoke_generation():
    """Fast check to ensure API connectivity."""
    service = AIService()
    ans = service.get_response("Hello", stream=False)
    assert ans
    assert len(ans) > 0

def test_comprehensive_evaluation(llm, embeddings, logger):
    """
    Evaluates model on Relevancy, Correctness, Recall, and Precision using external dataset.
    """
    # 1. Load Test Data
    data_path = os.path.join(os.path.dirname(__file__), "test_data.json")
    with open(data_path, "r") as f:
        test_items = json.load(f)
        
    questions = [i["question"] for i in test_items]
    ground_truths = [i["ground_truth"] for i in test_items]
    contexts = [i["context"] for i in test_items]
    
    # 2. Get AI Responses
    service = AIService()
    answers = []
    logger.info(f"Querying Model for {len(questions)} evaluation questions...")
    for q in questions:
        # Use simple prompt, stripping complex logic to ensure Ragas parsing works well
        ans = service.get_response(q, stream=False)
        answers.append(ans)
    
    # 3. Create Dataset
    data = {
        'question': questions,
        'answer': answers,
        'contexts': contexts,
        'ground_truth': ground_truths
    }
    dataset = Dataset.from_dict(data)
    
    # 4. Ragas Evaluation
    logger.info("Running Ragas Metrics...")
    results = evaluate(
        dataset=dataset,
        metrics=[answer_relevancy, answer_correctness, context_recall, context_precision],
        llm=llm,
        embeddings=embeddings
    )
    
    logger.info(f"Evaluation Results: {results}")
    
    # 5. Generate Chart
    plot_benchmark_comparison(results)
    
    # 6. Assertion
    try:
        correctness = results["answer_correctness"]
    except KeyError:
        correctness = 0.0

    try:
        if isinstance(correctness, (list, np.ndarray)):
            correctness = correctness[0]
        elif hasattr(correctness, 'item'):
            correctness = correctness.item()
    except: pass
    
    assert correctness > 0.5, f"Average Correctness {correctness} is below threshold 0.5"
