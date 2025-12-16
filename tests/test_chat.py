import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
from ragas import evaluate
from ragas.metrics import answer_relevancy, answer_correctness
from datasets import Dataset
from src.ai_service import AIService

def plot_benchmark_comparison(results, output_path="reports/performance_chart.png"):
    metrics = ["answer_relevancy", "answer_correctness"]
    labels = ["Relevancy", "Correctness"]
    
    scores = []
    for m in metrics:
        # EvaluateResult object does not support .get(), access via item
        try:
            val = results[m]
        except KeyError:
            val = 0.0

        # Robust conversion handles scalars, lists, arrays, and NaNs
        try:
            val_arr = np.atleast_1d(val)
            val_scalar = val_arr[0]
            if np.isnan(val_scalar):
                val_scalar = 0.0
            scores.append(float(val_scalar))
        except Exception:
            scores.append(0.0)
            
    benchmarks = [0.8, 0.8] # Industry Standards
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 6))
    rects1 = ax.bar(x - width/2, scores, width, label='Nvidia Model', color='#76b900') # Nvidia Green
    rects2 = ax.bar(x + width/2, benchmarks, width, label='Industry Standard', color='gray', alpha=0.5)
    
    ax.set_ylabel('Score (0-1)')
    ax.set_title('AI Model Performance vs Industry Standards')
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
    # Create dir if not exists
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

def test_comprehensive_evaluation(llm, embeddings):
    """
    Evaluates model on Relevancy and Correctness, and generates a comparison chart.
    """
    # 1. Test Data
    questions = ["What is the capital of France?"]
    ground_truths = ["The capital of France is Paris."]
    
    # 2. Get AI Responses
    service = AIService()
    answers = []
    print("\nQuerying Model for Evaluation...")
    for q in questions:
        ans = service.get_response(q, stream=False)
        answers.append(ans)
    
    # 3. Create Dataset
    data = {
        'question': questions,
        'answer': answers,
        'contexts': [["N/A"]],
        'ground_truth': ground_truths
    }
    dataset = Dataset.from_dict(data)
    
    # 4. Ragas Evaluation
    print("Running Ragas Metrics...")
    results = evaluate(
        dataset=dataset,
        metrics=[answer_relevancy, answer_correctness],
        llm=llm,
        embeddings=embeddings
    )
    
    print(f"\nEvaluation Results: {results}")
    
    # 5. Generate Chart
    plot_benchmark_comparison(results)
    
    # 6. Assertion
    # Use robust extraction for assertion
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
    
    assert correctness > 0.5, f"Correctness {correctness} is below threshold 0.5"
