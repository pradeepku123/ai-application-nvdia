from openai import OpenAI
from src.config import Config

class AIService:
    def __init__(self):
        Config.validate()
        self.client = OpenAI(
            base_url=Config.NVIDIA_BASE_URL,
            api_key=Config.NVIDIA_API_KEY
        )

    def get_response(self, query: str, stream: bool = True) -> str:
        """
        Fetches a response from the Nvidia Nemotron model.
        
        Args:
            query (str): The user input prompt.
            stream (bool): Whether to stream the response (print to stdout) or just return it.
        
        Returns:
            str: The complete generated response.
        """
        completion = self.client.chat.completions.create(
            model=Config.MODEL_NAME,
            messages=[{"content": query, "role": "user"}],
            temperature=1,
            top_p=1,
            max_tokens=2048,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            stream=True
        )

        full_response = ""
        for chunk in completion:
            # Check for reasoning content (if needed for logging, currently ignored)
            # reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
            
            content = chunk.choices[0].delta.content
            if content is not None:
                if stream:
                    print(content, end="")
                full_response += content
        
        if stream:
            print() # Ensure newline after stream
            
        return full_response
