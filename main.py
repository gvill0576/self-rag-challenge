from src.pipeline import SelfRAGPipeline, self_rag_pipeline, basic_rag
from src.memory import ConversationalMemory

def print_help():
    print("""
Commands:
  /basic <query>    Run basic RAG (no validation)
  /self <query>     Run Self-RAG (with validation)
  /compare <query>  Compare basic vs Self-RAG side by side
  /chat             Enter conversational mode with memory
  /exit             Exit conversational mode
  /clear            Clear conversation history
  /test             Run test suite
  /help             Show this help
  quit              Exit the program
""")

def main():
    print("=" * 60)
    print("SELF-VALIDATING RAG SYSTEM")
    print("=" * 60)

    pipeline = SelfRAGPipeline()
    memory = ConversationalMemory()
    chat_mode = False

    print("Type /help for commands\n")

    while True:
        prompt_text = "Chat> " if chat_mode else "> "
        user_input = input(prompt_text).strip()

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else None

            if cmd == "/help":
                print_help()
            elif cmd == "/basic" and arg:
                result = pipeline.basic_rag(arg)
                print(f"\nAnswer: {result['answer']}\n")
            elif cmd == "/self" and arg:
                result = pipeline.self_rag(arg)
                print(f"\nAnswer: {result['answer']}")
                print(f"Confidence: {result['confidence']}\n")
            elif cmd == "/compare" and arg:
                pipeline.compare(arg)
            elif cmd == "/chat":
                chat_mode = True
                print("Entering chat mode. Type /exit to leave.\n")
            elif cmd == "/exit":
                chat_mode = False
                memory.clear()
                print("Exited chat mode.\n")
            elif cmd == "/clear":
                memory.clear()
            elif cmd == "/test":
                import subprocess
                subprocess.run(["pytest", "tests/", "-v"])
            else:
                print("Unknown command. Type /help\n")

        elif chat_mode:
            expanded = memory.expand_query(user_input)
            if expanded != user_input:
                print(f"Expanded: {expanded}")
            result = self_rag_pipeline(expanded)
            memory.add(user_input, result["answer"])
            print(f"\nAssistant: {result['answer']}")
            print(f"Confidence: {result['confidence']}\n")

        else:
            result = self_rag_pipeline(user_input)
            print(f"\nAnswer: {result['answer']}")
            print(f"Confidence: {result['confidence']}\n")

if __name__ == "__main__":
    main()
