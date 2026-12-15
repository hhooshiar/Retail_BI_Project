
from sqlalchemy import text
from db import engine


def test_database_connection():
    """Test the connection to the PostgreSQL database."""

    try:
        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT 1")
            )

            print("Connection successful!")
            print("Result:", result.scalar())

    except Exception as error:

        print("Connection failed!")
        print(f"Error: {error}")

        raise

    finally:

        engine.dispose()


if __name__ == "__main__":
    test_database_connection()
