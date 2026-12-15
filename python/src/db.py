
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL


# Load environment variables from .env
load_dotenv()


# Read database configuration
required_variables = [
    "DB_USER",
    "DB_PASSWORD",
    "DB_HOST",
    "DB_PORT",
    "DB_NAME"
]

missing_variables = [
    variable
    for variable in required_variables
    if not os.getenv(variable)
]

if missing_variables:
    raise ValueError(
        f"Missing database environment variables: {missing_variables}"
    )


# Create database connection URL
db_url = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT")),
    database=os.getenv("DB_NAME")
)


# Create SQLAlchemy engine
engine = create_engine(
    db_url,
    pool_pre_ping=True
)
