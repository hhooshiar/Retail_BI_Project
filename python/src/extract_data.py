
import pandas as pd
from sqlalchemy import text

from db import engine


def extract_sales_data():

    query = """
        SELECT *
        FROM vw_fact_sales;
    """

    with engine.connect() as connection:
        df = pd.read_sql_query(
            text(query),
            connection
        )

    df["orderdate"] = pd.to_datetime(
        df["orderdate"],
        errors="coerce"
    )

    df["year"] = df["orderdate"].dt.year
    df["month"] = df["orderdate"].dt.month
    df["month_name"] = df["orderdate"].dt.month_name()

    return df


def extract_order_item_level_data():
   
    query = """
        SELECT *
        FROM vw_fact_order_items;
    """

    with engine.connect() as connection:
        df = pd.read_sql_query(
            text(query),
            connection
        )

    df["orderdate"] = pd.to_datetime(
        df["orderdate"],
        errors="coerce"
    )

    df["year"] = df["orderdate"].dt.year
    df["month"] = df["orderdate"].dt.month
    df["month_name"] = df["orderdate"].dt.month_name()

    return df
