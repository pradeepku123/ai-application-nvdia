from src.rag_service import RAGService
import os

def main():
    try:
        # Initialize RAG Service (Loads config automatically)
        rag = RAGService()
        
        # Define data directory (ensure absolute path)
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        
        # Ingest Data
        rag.ingest_data(data_dir)
        
        # Query
        question = "What is NVIDIA known for?"
        response = rag.query(question)
        
        print("\n=== Answer ===")
        print(response['result'])
        print("\n=== Sources ===")
        for doc in response['source_documents']:
            print(f"- {doc.metadata.get('source', 'Unknown')}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
