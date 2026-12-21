
from app.services.conversation_service import (
    create_session,
    save_message,
    get_conversation_history,
    get_all_sessions
)


def main():
    session_id = create_session(
        "ResearchPilot PostgreSQL Memory Test"
    )

    save_message(
        session_id,
        "user",
        "Explain Retrieval-Augmented Generation."
    )

    save_message(
        session_id,
        "assistant",
        "RAG combines retrieval with language generation."
    )

    print("\nSESSION ID:", session_id)

    print("\nCONVERSATION HISTORY:")
    for message in get_conversation_history(session_id):
        print(f"{message['role']}: {message['content']}")

    print("\nALL SESSIONS:")
    for session in get_all_sessions():
        print(session)


if __name__ == "__main__":
    main()
