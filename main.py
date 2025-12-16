from src.ai_service import AIService

def main():
    try:
        service = AIService()
        service.get_response("what can i do")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
