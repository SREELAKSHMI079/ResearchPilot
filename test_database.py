
from app.services.database import Base, engine, test_connection
from app.models.conversation import ResearchSession, ResearchMessage


def main():
    if test_connection():
        print("PostgreSQL connected successfully!")

        Base.metadata.create_all(bind=engine)

        print("ResearchPilot database tables created successfully!")


if __name__ == "__main__":
    main()
