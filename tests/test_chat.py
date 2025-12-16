import pytest
from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness
from datasets import Dataset
from src.ai_service import AIService

def test_chat_response_relevancy(llm, embeddings):
    """
    Test that the AI response is relevant to the user query.
    """
    question = "what can i do"
    
    # Get response from the application
    service = AIService()
    answer = service.get_response(question, stream=False)
    
    # Construct dataset for Ragas
    data = {
        'question': [question],
        'answer': [answer],
        'contexts': [["N/A"]], # No context for this open-ended query
        'ground_truth': ["N/A"]
    }
    dataset = Dataset.from_dict(data)
    
    # Run evaluation
    results = evaluate(
        dataset=dataset,
        metrics=[answer_relevancy],
        llm=llm,
        embeddings=embeddings
    )
    
    print(f"\nEvaluation Results: {results}")
    
    score = results['answer_relevancy']
    # Handle case where score might be a list or single value
    if isinstance(score, list):
        score = score[0]
    
    print(f"Final Score: {score}")
    assert score > 0.1, f"Relevancy score {score} is too low"

def test_chat_response_not_empty():
    """
    Basic test to ensure response is generated.
    """
    question = "Hello"
    service = AIService()
    answer = service.get_response(question, stream=False)
    assert answer is not None
    assert len(answer) > 0
