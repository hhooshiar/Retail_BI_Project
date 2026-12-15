
import pandas as pd
import extract_data

# --------------------------------------------------
# 1. Dataset Overview
# --------------------------------------------------

def dataset_overview(df, dataset_name):

    print(f"\n{dataset_name} Overview")
    print("-" * 40)

    print("Shape:", df.shape)
    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())


# --------------------------------------------------
# 2. Sales Data Validation
# --------------------------------------------------

def validate_sales_data(df):

    print("\nSales Data Validation")
    print("-" * 40)

    # Duplicate OrderIDs
    print(
        "Duplicate OrderIDs:",
        df["orderid"].duplicated().sum()
    )

    # Business Rule Validation
    print("\nBusiness Rule Violations:")

    print(
        "Invalid Revenue:",
        (df["orderrevenue"] < 0).sum()
    )

    print(
        "Invalid Cost:",
        (df["ordercost"] < 0).sum()
    )

    print(
        "Invalid Quantity:",
        (df["totalquantity"] <= 0).sum()
    )

    # Profit Calculation Validation
    profit_difference = (
        df["orderrevenue"]
        - df["ordercost"]
        - df["orderprofit"]
    ).abs()

    print(
        "\nIncorrect Profit Calculations:",
        (profit_difference > 0.01).sum()
    )

    # Date Validation
    print(
        "\nInvalid Dates:",
        df["orderdate"].isna().sum()
    )

    print(
        "Date Range:",
        df["orderdate"].min(),
        "to",
        df["orderdate"].max()
    )


# --------------------------------------------------
# 3. Customer Data Consistency
# --------------------------------------------------

def validate_customer_consistency(df):

    name_counts = (
        df.groupby("customerid")["firstname"]
        .nunique()
    )

    country_counts = (
        df.groupby("customerid")["country"]
        .nunique()
    )

    inconsistent_names = name_counts[name_counts > 1]
    inconsistent_countries = country_counts[country_counts > 1]

    print("\nCustomer Data Consistency")
    print("-" * 40)

    print("Total Customers:", df["customerid"].nunique())

    print("Customers with inconsistent names:",
        len(inconsistent_names)
    )

    print("Customers with inconsistent countries:",
        len(inconsistent_countries)
    )


# --------------------------------------------------
# 4. Sales Reconciliation
# --------------------------------------------------

def reconcile_sales_data(df_sales, df_order):

    grouped_order = (
        df_order.groupby("orderid")
        .agg(
            totalrevenue=("linerevenue", "sum"),
            totalcost=("linecost", "sum"),
            totalprofit=("lineprofit", "sum")
        )
        .reset_index()
    )

    sales_columns = [
        "orderid",
        "orderrevenue",
        "ordercost",
        "orderprofit"
    ]

    merged_df = pd.merge(
        grouped_order,
        df_sales[sales_columns],
        on="orderid",
        how="outer",
        suffixes=("_orders", "_sales"),
        indicator=True
    )

    print("\nSales Reconciliation")
    print("-" * 40)

    print("Matching Orders:", (merged_df["_merge"] == "both").sum())
    print("Orders Only in Order Items:", (merged_df["_merge"] == "left_only").sum())
    print("Orders Only in Sales:", (merged_df["_merge"] == "right_only").sum())

    matched_orders = merged_df[merged_df["_merge"] == "both"].copy()

    metrics = {
        "Revenue": ("totalrevenue", "orderrevenue"),
        "Cost": ("totalcost", "ordercost"),
        "Profit": ("totalprofit", "orderprofit")
    }

    for metric, columns in metrics.items():

        difference = (
            matched_orders[columns[0]]
            - matched_orders[columns[1]]
        ).abs()

        print(
            f"{metric} Mismatches:",
            (difference > 0.01).sum()
        )


# --------------------------------------------------
# 5. Order Item Validation
# --------------------------------------------------

def validate_order_items(df_sales, df_order):

    invalid_order_mask = ~df_order["orderid"].isin(df_sales["orderid"])

    invalid_order_ids = (
        df_order.loc[invalid_order_mask, "orderid"]
        .unique()
    )

    print("\nOrder Item Validation")
    print("-" * 40)

    print(
        "Invalid Order Item Rows:",
        invalid_order_mask.sum()
    )

    print(
        "Number of Unique Invalid OrderIDs:",
        len(invalid_order_ids)
    )


# --------------------------------------------------
# 6. Run Data Quality Checks
# --------------------------------------------------

if __name__ == "__main__":

    df_sales = extract_data.extract_sales_data()
    df_order = extract_data.extract_order_item_level_data()

    dataset_overview(df_sales, "Sales Dataset")
    dataset_overview(df_order, "Order Items Dataset")

    validate_sales_data(df_sales)
    validate_customer_consistency(df_sales)
    reconcile_sales_data(df_sales, df_order)
    validate_order_items(df_sales, df_order)