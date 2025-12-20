import pytest
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import Config

def pytest_html_report_title(report):
    report.title = "Nvidia AI Application Test Report"

@pytest.fixture(scope="session")
def api_key():
    Config.validate()
    return Config.NVIDIA_API_KEY

@pytest.fixture(scope="session")
def llm(api_key):
    return ChatOpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
        model="nvidia/nemotron-3-nano-30b-a3b",
        temperature=0.1
    )

import logging

@pytest.fixture(scope="session")
def logger():
    logger = logging.getLogger(__name__)
    return logger

@pytest.fixture(scope="session", autouse=True)
def setup_logging(logger):
    logger.info("Starting Test Session")
    yield
    logger.info("Finished Test Session")

@pytest.fixture(scope="session")
def embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
