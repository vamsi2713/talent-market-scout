
from langgraph.types import Command

from app.graph.builder import build_graph


def inspect_message_history(messages):
    print("\n--- MESSAGE HISTORY DIAGNOSTIC ---")

    for index, message in enumerate(messages):
        print(f"\nMessage {index + 1}")
        print("Class:", type(message).__name__)
        print("Type:", message.type)
        print("Content:", str(message.content)[:200])

        if hasattr(message, "tool_calls"):
            print("Tool calls:", message.tool_calls)

        if hasattr(message, "tool_call_id"):
            print("Tool call ID:", message.tool_call_id)

        if hasattr(message, "name"):
            print("Name:", message.name)


def main() -> None:
    graph = build_graph(enable_retrieval=True)

    initial_state = {
        "request": {
            "role": "Python Developer",
            "location": "Bengaluru, India",
            "seniority": "any",
            "work_mode": "any",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "messages": [],
        "tool_call_count": 0,
        "postings": [],
        "errors": [],
        "warnings": [],
    }

    config = {
        "configurable": {
            "thread_id": "retrieval-test-001"
        }
    }

    print("Starting LangGraph retrieval test...\n")

    try:
       result = graph.invoke(initial_state, config=config)

    except Exception as exc:
        print("\nGraph execution failed:", repr(exc))

        snapshot = graph.get_state(config)

        messages = snapshot.values.get("messages", [])

        inspect_message_history(messages)

        print("\nLast checkpointed node:", snapshot.next)

        print("\nMessages in checkpoint:")

        for index, message in enumerate(
            snapshot.values.get("messages", [])
        ):
            print(f"\nMessage {index + 1}")
            print("Type:", message.type)
            print("ID:", message.id)
            print("Name:", getattr(message, "name", None))
            print(
                "Tool call ID:",
                getattr(message, "tool_call_id", None),
            )
            print("Tool calls:", getattr(message, "tool_calls", []))
            print("Content:", str(message.content)[:500])

        raise

    print("\nGraph execution completed.")
    print("Execution status:", result.get("execution_status"))
    print("Tool calls:", result.get("tool_call_count", 0))
    print("Errors:", result.get("errors", []))

    print("\nConversation history:")

    for message in result.get("messages", []):
        print("\nMessage type:", message.type)

        if message.type == "ai":
            print("Tool calls:", message.tool_calls)

        print("Content:", message.content)

    print("\nRetrieved postings stored in state:")
    print("Count:", len(result.get("postings", [])))


if __name__ == "__main__":
    main()
