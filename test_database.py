from app.services.database import test_connection as check_database_connection


def test_connection_success():
    assert check_database_connection() is True