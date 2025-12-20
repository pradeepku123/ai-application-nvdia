import os
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from src.config import Config

import logging

logger = logging.getLogger(__name__)

class RAGService:
    def __init__(self):
        Config.validate()
        self.llm = ChatNVIDIA(
            model=Config.MODEL_NAME,
            api_key=Config.NVIDIA_API_KEY,
            temperature=0.2,
            top_p=0.7,
            max_tokens=1024,
        )
        self.embeddings = NVIDIAEmbeddings(
            model=Config.NVIDIA_EMBEDDING_MODEL,
            api_key=Config.NVIDIA_API_KEY,
            truncate="END"
        )
        self.vector_store = None
        self.chain = None

    def load_documents(self, directory_path: str):
        """Loads documents from a directory returning a list of Documents."""
        logger.info(f"Loading documents from {directory_path}...")
        
        # Load documents (PDFs and Text files)
        pdf_loader = DirectoryLoader(directory_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
        text_loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=TextLoader)
        
        docs = []
        try:
            docs.extend(pdf_loader.load())
        except Exception as e:
            logger.warning(f"No PDFs found or error loading PDFs: {e}")
            
        try:
            docs.extend(text_loader.load())
        except Exception as e:
            logger.warning(f"No text files found or error loading text files: {e}")
            
        if not docs:
            logger.warning("No documents found.")
            return []

        logger.info(f"Loaded {len(docs)} documents.")
        return docs

    def ingest_data(self, directory_path: str):
        """Loads data from a directory, creates embeddings, and initializes the vector store."""
        docs = self.load_documents(directory_path)
        if not docs:
            return

        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        logger.info(f"Created {len(splits)} chunks.")

        # Create Vector Store
        logger.info("Creating embeddings and vector store...")
        self.vector_store = FAISS.from_documents(documents=splits, embedding=self.embeddings)
        logger.info("Vector store created.")

        # Initialize Chain with LCEL
        retriever = self.vector_store.as_retriever()
        
        template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
        prompt = ChatPromptTemplate.from_template(template)
        
        self.chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def query(self, question: str):
        """Queries the RAG system."""
        if not self.chain:
            return {"result": "Please ingest data first using ingest_data().", "source_documents": []}
        
        logger.info(f"Querying: {question}")
        # LCEL returns string directly with StrOutputParser
        result_text = self.chain.invoke(question)
        
        # To get source documents, we would need to run the retriever separately or change the chain.
        # For simplicity, we'll retrieve again or just return the text.
        # But main.py expects source_documents.
        
        # Adjusted chain to return context as well?
        # Typically LCEL returns just the output.
        # We can fetch docs separately for display.
        
        # Let's fix this properly.
        # We want to return both.
        
        docs = self.vector_store.as_retriever().invoke(question)
        
        return {
            "result": result_text,
            "source_documents": docs
        }
