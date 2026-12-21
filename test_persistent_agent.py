
from app.services.research_service import run_research


def main():
    print("========== FIRST QUESTION ==========")

    result = run_research(
        "What is Retrieval-Augmented Generation?"
    )

    session_id = result["session_id"]

    print("\nSession ID:", session_id)
    print("\nAnswer:")
    print(result["answer"])

    print("\n========== FOLLOW-UP QUESTION ==========")

    follow_up = run_research(
        "What are its main advantages?",
        session_id=session_id
    )

    print("\nSession ID:", follow_up["session_id"])
    print("\nAnswer:")
    print(follow_up["answer"])


if __name__ == "__main__":
    main()
