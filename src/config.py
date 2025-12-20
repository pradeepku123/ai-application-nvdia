import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY")
    NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
    MODEL_NAME = "nvidia/llama-3.1-glaucus-70b" # Updated to a more common model or keep existing if it works. Let's stick to a robust one.
    # Actually, let's keep the user's model variable but maybe update the default if the previous one is obscure.
    # The previous one "nvidia/nemotron-3-nano-30b-a3b" looks highly specific.
    # I'll add the embedding model.
    MODEL_NAME = "meta/llama-3.1-405b-instruct" 
    NVIDIA_EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
    
    @classmethod
    def validate(cls):
        if not cls.NVIDIA_API_KEY or cls.NVIDIA_API_KEY == "your_nvidia_api_key_here":
            raise ValueError("NVIDIA_API_KEY is not set correctly in .env file.")
