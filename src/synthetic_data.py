import os
import json
import asyncio
from ragas.testset import TestsetGenerator
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from src.config import Config
from src.rag_service import RAGService

async def generate_synthetic_data(output_file: str = "tests/synthetic_data.json", test_size: int = 5):
    """
    Generates synthetic Q&A pairs from the data directory.
    """
    print("Initializing Synthetic Data Generator...")
    Config.validate()
    
    # 1. Setup Models
    generator_llm = ChatNVIDIA(
        model=Config.MODEL_NAME,
        api_key=Config.NVIDIA_API_KEY,
        temperature=0.5, # Slightly higher temp for creative generation
        max_tokens=1024
    )
    critic_llm = ChatNVIDIA(
        model=Config.MODEL_NAME,
        api_key=Config.NVIDIA_API_KEY,
        temperature=0.1
    )
    embeddings = NVIDIAEmbeddings(
        model=Config.NVIDIA_EMBEDDING_MODEL,
        api_key=Config.NVIDIA_API_KEY,
        truncate="END"
    )
    
    # Wrap for Ragas
    ragas_generator_llm = LangchainLLMWrapper(generator_llm)
    ragas_critic_llm = LangchainLLMWrapper(critic_llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
    
    # 2. Initialize Generator
    generator = TestsetGenerator(
        llm=ragas_generator_llm, 
        embedding_model=ragas_embeddings
    )
    
    # 3. Load Documents
    rag_service = RAGService()
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    
    docs = rag_service.load_documents(data_dir)
    if not docs:
        print("No documents found. Skipping generation.")
        return

    print(f"Generating {test_size} test samples from {len(docs)} documents...")
    
    # 4. Generate
    # Ragas expects a list of Langchain Documents.
    # generate_with_langchain_docs is the method in recent versions?
    # Or just generate(documents=docs, test_size=...)
    
    try:
        testset = generator.generate_with_langchain_docs(docs, testset_size=test_size)
    except AttributeError:
        # Fallback for older/newer versions if method name differs
        print("Falling back to standard generate method...")
        testset = generator.generate(docs, test_size=test_size)

    # 5. Save
    print("Generation complete. Processing results...")
    df = testset.to_pandas()
    print(f"Generated Columns: {df.columns.tolist()}")
    print(f"First row: {df.iloc[0].to_dict()}")
    
    # Convert to our JSON format
    output_data = []
    for _, row in df.iterrows():
        # Ragas 0.4+ column names might vary
        question = row.get("user_input") or row.get("question") or ""
        ground_truth = row.get("reference") or row.get("ground_truth") or row.get("ground_truths") or ""
        contexts = row.get("reference_contexts") or row.get("contexts") or []
        
        # If contexts is list of strings, good. If it is a list of objects, we might need to extract.
        # Ragas usually gives list of strings.
        
        item = {
            "question": question,
            "ground_truth": ground_truth,
            "context": list(contexts) if isinstance(contexts, (list, tuple)) else [str(contexts)]
        }
        output_data.append(item)
        
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)
        
    print(f"Saved {len(output_data)} synthetic samples to {output_file}")

if __name__ == "__main__":
    # Run async main
    import asyncio
    asyncio.run(generate_synthetic_data())
