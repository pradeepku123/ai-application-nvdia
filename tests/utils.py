import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_benchmark_comparison(results, output_path="reports/rag_performance_chart.png", title="RAG Evaluation Results"):
    metrics = ["answer_relevancy", "answer_correctness", "context_recall", "context_precision"]
    labels = ["Relevancy", "Correctness", "Recall", "Precision"]
    
    scores = []
    for m in metrics:
        try:
            val = results[m]
        except KeyError:
            val = 0.0

        try:
            # Handle list/numpy/scalar variations
            val_arr = np.atleast_1d(val)
            val_scalar = val_arr[0] if val_arr.size > 0 else 0.0
            if np.isnan(val_scalar):
                val_scalar = 0.0
            scores.append(float(val_scalar))
        except Exception:
            scores.append(0.0)
            
    benchmarks = [0.85, 0.85, 0.85, 0.85] 
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, scores, width, label='RAG System', color='#76b900') 
    rects2 = ax.bar(x + width/2, benchmarks, width, label='Target', color='gray', alpha=0.5)
    
    ax.set_ylabel('Score (0-1)')
    ax.set_title(title)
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
