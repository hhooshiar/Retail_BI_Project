
import pandas as pd
import numpy as np
from scipy import stats

from extract_data import (
    extract_sales_data,
    extract_order_item_level_data
)

# ============================================================
# 1. Sales Trend and Revenue Analysis
# ============================================================

def analyze_sales_trends(df_sales):
    """Analyze monthly sales performance and revenue trends."""

    monthly_performance = (
        df_sales.groupby(["year", "month"])
        .agg(
            number_of_orders=("orderid", "nunique"),
            total_revenue=("orderrevenue", "sum"),
            total_cost=("ordercost", "sum"),
            total_profit=("orderprofit", "sum"),
            average_order_value=("orderrevenue", "mean")
        )
        .reset_index()
        .sort_values(["year", "month"])
    )

    monthly_performance = monthly_performance.assign(
        profit_margin_pct=lambda x: x["total_profit"] / x["total_revenue"] * 100,
        revenue_change=lambda x: x["total_revenue"].diff(),
        revenue_growth_pct=lambda x: x["total_revenue"].pct_change() * 100,
        orders_change=lambda x: x["number_of_orders"].diff(),
        orders_growth_pct=lambda x: x["number_of_orders"].pct_change() * 100
    )

    monthly_performance["sales_month"] = pd.to_datetime(
        monthly_performance[["year", "month"]].assign(day=1)
    )

    # Decompose revenue change into volume and AOV effects.
    monthly_performance["previous_orders"] = (
        monthly_performance["number_of_orders"].shift(1)
    )
    monthly_performance["previous_aov"] = (
        monthly_performance["average_order_value"].shift(1)
    )

    monthly_performance["volume_effect"] = (
        (monthly_performance["number_of_orders"]
         - monthly_performance["previous_orders"])
        * monthly_performance["previous_aov"]
    )

    monthly_performance["aov_effect"] = (
        monthly_performance["number_of_orders"]
        * (
            monthly_performance["average_order_value"]
            - monthly_performance["previous_aov"]
        )
    )

    monthly_performance["effect_check_diff"] = (
        monthly_performance["revenue_change"]
        - monthly_performance["volume_effect"]
        - monthly_performance["aov_effect"]
    )

    return monthly_performance


def analyze_revenue_pareto(df_sales):
    """Identify the orders contributing most to total revenue."""

    pareto_df = (
        df_sales[["orderid", "orderrevenue"]]
        .sort_values("orderrevenue", ascending=False)
        .reset_index(drop=True)
    )

    pareto_df["cumulative_revenue"] = (
        pareto_df["orderrevenue"].cumsum()
    )

    pareto_df["cumulative_revenue_pct"] = (
        pareto_df["cumulative_revenue"]
        / pareto_df["orderrevenue"].sum() * 100
    )

    orders_for_80 = (
        pareto_df["cumulative_revenue_pct"].lt(80).sum() + 1
    )

    summary = {
        "total_orders": len(pareto_df),
        "orders_for_80_percent_revenue": orders_for_80,
        "orders_share_pct": orders_for_80 / len(pareto_df) * 100
    }

    return pareto_df, summary


def analyze_country_performance(df_sales):
    """Compare sales and profitability across countries."""

    country_performance = (
        df_sales.groupby("country")
        .agg(
            number_of_orders=("orderid", "nunique"),
            total_revenue=("orderrevenue", "sum"),
            total_cost=("ordercost", "sum"),
            total_profit=("orderprofit", "sum"),
            average_order_value=("orderrevenue", "mean"),
            average_order_profit=("orderprofit", "mean")
        )
        .sort_values("total_revenue", ascending=False)
    )

    country_performance["revenue_share_pct"] = (
        country_performance["total_revenue"]
        / country_performance["total_revenue"].sum() * 100
    )

    country_performance["cumulative_revenue"] = (
        country_performance["total_revenue"].cumsum()
    )

    country_performance["cumulative_revenue_share_pct"] = (
        country_performance["cumulative_revenue"]
        / country_performance["total_revenue"].sum() * 100
    )

    country_performance["profit_margin_pct"] = (
        country_performance["total_profit"]
        / country_performance["total_revenue"] * 100
    )

    return country_performance.reset_index()


# ============================================================
# 2. Product Performance and ABC Analysis
# ============================================================

def analyze_product_performance(df_order):
    """Calculate product-level performance and ABC classification."""

    product_performance = (
        df_order.groupby(["productid", "productname"])
        .agg(
            total_quantity=("quantity", "sum"),
            number_of_orders=("orderid", "nunique"),
            total_revenue=("linerevenue", "sum"),
            total_cost=("linecost", "sum"),
            total_profit=("lineprofit", "sum"),
            average_selling_price=("unitprice", "mean")
        )
        .sort_values("total_revenue", ascending=False)
    )

    product_performance["profit_margin_pct"] = (
        product_performance["total_profit"]
        / product_performance["total_revenue"] * 100
    )

    product_performance["revenue_share_pct"] = (
        product_performance["total_revenue"]
        / product_performance["total_revenue"].sum() * 100
    )

    product_performance["weighted_average_selling_price"] = (
        product_performance["total_revenue"]
        / product_performance["total_quantity"]
    )

    product_performance["cumulative_revenue"] = (
        product_performance["total_revenue"].cumsum()
    )

    product_performance["cumulative_revenue_pct"] = (
        product_performance["cumulative_revenue"]
        / product_performance["total_revenue"].sum() * 100
    )

    product_performance["abc_category"] = pd.cut(
        product_performance["cumulative_revenue_pct"],
        bins=[0, 80, 95, np.inf],
        labels=["A", "B", "C"],
        include_lowest=True
    )

    abc_metrics = (
        product_performance.groupby(
            "abc_category",
            observed=False
        )
        .agg(
            total_products=("total_revenue", "size"),
            total_revenue=("total_revenue", "sum")
        )
        .assign(
            product_share_pct=lambda x:
                x["total_products"] / x["total_products"].sum() * 100,
            revenue_share_pct=lambda x:
                x["total_revenue"] / x["total_revenue"].sum() * 100
        )
    )

    return product_performance, abc_metrics


# ============================================================
# 3. Customer Performance and Purchase Behavior
# ============================================================

def analyze_customer_performance(df_sales):
    """Calculate customer revenue, profit and purchase metrics."""

    customer_performance = (
        df_sales.groupby(["customerid", "firstname"])
        .agg(
            number_of_orders=("orderid", "nunique"),
            total_revenue=("orderrevenue", "sum"),
            total_cost=("ordercost", "sum"),
            total_profit=("orderprofit", "sum"),
            average_order_value=("orderrevenue", "mean"),
            average_order_profit=("orderprofit", "mean"),
            first_order_date=("orderdate", "min"),
            last_order_date=("orderdate", "max")
        )
        .sort_values("total_revenue", ascending=False)
    )

    snapshot_date = df_sales["orderdate"].max() + pd.Timedelta(days=1)

    customer_performance["customer_lifetime_days"] = (
        customer_performance["last_order_date"]
        - customer_performance["first_order_date"]
    ).dt.days

    customer_performance["days_since_last_order"] = (
        snapshot_date - customer_performance["last_order_date"]
    ).dt.days

    customer_performance["profit_margin_pct"] = (
        customer_performance["total_profit"]
        / customer_performance["total_revenue"] * 100
    )

    customer_performance["revenue_share_pct"] = (
        customer_performance["total_revenue"]
        / customer_performance["total_revenue"].sum() * 100
    )

    customer_performance["cumulative_revenue"] = (
        customer_performance["total_revenue"].cumsum()
    )

    customer_performance["cumulative_revenue_pct"] = (
        customer_performance["cumulative_revenue"]
        / customer_performance["total_revenue"].sum() * 100
    )

    # Revenue-based customer segments.
    customer_performance["revenue_rank_pct"] = (
        customer_performance["total_revenue"]
        .rank(method="first", ascending=False, pct=True)
    )

    customer_performance["customer_segment"] = np.select(
        [
            customer_performance["revenue_rank_pct"] <= 0.20,
            customer_performance["revenue_rank_pct"] <= 0.50
        ],
        ["High Value", "Medium Value"],
        default="Low Value"
    )

    customer_segment_metrics = (
        customer_performance.groupby("customer_segment")
        .agg(
            number_of_customers=("total_revenue", "size"),
            total_revenue=("total_revenue", "sum"),
            average_customer_revenue=("total_revenue", "mean"),
            total_profit=("total_profit", "sum")
        )
        .assign(
            customer_share_pct=lambda x: x["number_of_customers"]
                / x["number_of_customers"].sum() * 100,
            revenue_share_pct=lambda x:
                x["total_revenue"]
                / x["total_revenue"].sum() * 100,
            profit_margin_pct=lambda x:
                x["total_profit"] / x["total_revenue"] * 100
        )
    )

    return customer_performance, customer_segment_metrics


def analyze_purchase_frequency(df_sales, customer_performance):
    """Analyze recency, purchase frequency and time between orders."""

    df_customer_orders = (
        df_sales.sort_values(
            ["customerid", "orderdate", "orderid"]
        )
        .copy()
    )

    df_customer_orders["days_between_orders"] = (
        df_customer_orders.groupby("customerid")["orderdate"]
        .diff()
        .dt.days
    )

    average_days_between_orders = (
        df_customer_orders.groupby("customerid")["days_between_orders"]
        .mean()
        .rename("average_days_between_orders")
    )

    purchase_metrics = customer_performance.join(
        average_days_between_orders
    )

    frequent_customers = (
        purchase_metrics[
            purchase_metrics["average_days_between_orders"] <= 30
        ]
        .sort_values("average_days_between_orders")
    )

    inactive_customers = (
        purchase_metrics[
            purchase_metrics["days_since_last_order"] > 180
        ]
        .sort_values("days_since_last_order", ascending=False)
    )

    one_time_customers = purchase_metrics[
        purchase_metrics["number_of_orders"] == 1
    ]

    purchase_interval_stats = (
        df_customer_orders["days_between_orders"]
        .dropna()
        .describe()
    )

    return (
        purchase_metrics,
        frequent_customers,
        inactive_customers,
        one_time_customers,
        purchase_interval_stats
    )


# ============================================================
# 4. RFM Analysis
# ============================================================

def analyze_rfm(customer_performance):
    """Score customers based on Recency, Frequency and Monetary value."""

    rfm = (
        customer_performance[
            [
                "days_since_last_order",
                "number_of_orders",
                "total_revenue"
            ]
        ]
        .rename(columns={
            "days_since_last_order": "recency",
            "number_of_orders": "frequency",
            "total_revenue": "monetary"
        })
        .copy()
    )

    # Rank first to handle tied values safely in qcut.
    rfm["recency_score"] = pd.qcut(
        rfm["recency"].rank(method="first", ascending=False),
        q=5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["frequency_score"] = pd.qcut(
        rfm["frequency"].rank(method="first"),
        q=5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["monetary_score"] = pd.qcut(
        rfm["monetary"].rank(method="first"),
        q=5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["rfm_score"] = (
        rfm["recency_score"]
        + rfm["frequency_score"]
        + rfm["monetary_score"]
    )

    conditions = [
        (
            (rfm["recency_score"] >= 4)
            & (rfm["frequency_score"] >= 4)
            & (rfm["monetary_score"] >= 4)
        ),
        (
            (rfm["frequency_score"] >= 4)
            & (rfm["recency_score"] >= 3)
        ),
        (
            (rfm["recency_score"] >= 4)
            & (rfm["frequency_score"].isin([2, 3]))
        ),
        (
            (rfm["recency_score"] >= 4)
            & (rfm["frequency_score"] == 1)
        ),
        (
            (rfm["recency_score"] <= 2)
            & (rfm["frequency_score"] >= 3)
        ),
        (
            (rfm["recency_score"] <= 2)
            & (rfm["frequency_score"] <= 2)
        )
    ]

    choices = [
        "Champions",
        "Loyal Customers",
        "Potential Loyalists",
        "New Customers",
        "At Risk",
        "Hibernating"
    ]

    rfm["customer_segment"] = np.select(
        conditions,
        choices,
        default="Others"
    )

    rfm = rfm.join(
        customer_performance[["total_revenue", "total_profit"]]
    )

    rfm_segment_metrics = (
        rfm.groupby("customer_segment")
        .agg(
            number_of_customers=("monetary", "size"),
            total_revenue=("total_revenue", "sum"),
            average_customer_revenue=("total_revenue", "mean"),
            total_profit=("total_profit", "sum")
        )
        .assign(
            customer_share_pct=lambda x:
                x["number_of_customers"]
                / x["number_of_customers"].sum() * 100,
            revenue_share_pct=lambda x:
                x["total_revenue"]
                / x["total_revenue"].sum() * 100,
            profit_margin_pct=lambda x:
                x["total_profit"] / x["total_revenue"] * 100
        )
        .sort_values("total_revenue", ascending=False)
    )

    return rfm, rfm_segment_metrics


# ============================================================
# 5. Cohort Analysis
# ============================================================

def analyze_cohort_retention(df_sales):
    """Build customer cohort and monthly retention matrices."""

    customer_cohort = (
        df_sales.groupby("customerid")
        .agg(first_order_date=("orderdate", "min"))
        .reset_index()
    )

    customer_cohort["cohort_month"] = (
        customer_cohort["first_order_date"].dt.to_period("M")
    )

    customer_monthly_activity = (
        df_sales[["customerid", "orderdate"]]
        .assign(
            order_month=lambda x:
                x["orderdate"].dt.to_period("M")
        )
        [["customerid", "order_month"]]
        .drop_duplicates()
    )

    cohort_activity = customer_monthly_activity.merge(
        customer_cohort[["customerid", "cohort_month"]],
        on="customerid",
        how="left",
        validate="many_to_one"
    )

    cohort_activity["cohort_index"] = (
        (cohort_activity["order_month"].dt.year
         - cohort_activity["cohort_month"].dt.year) * 12
        + (
            cohort_activity["order_month"].dt.month
            - cohort_activity["cohort_month"].dt.month
        )
    )

    cohort_data = (
        cohort_activity.groupby(
            ["cohort_month", "cohort_index"]
        )["customerid"]
        .nunique()
        .reset_index(name="active_customers")
    )

    cohort_pivot = cohort_data.pivot(
        index="cohort_month",
        columns="cohort_index",
        values="active_customers"
    )

    cohort_size = cohort_pivot[0]

    retention_matrix = (
        cohort_pivot.div(cohort_size, axis=0) * 100
    )

    return cohort_data, cohort_pivot, retention_matrix


# ============================================================
# 6. Customer Churn Analysis
# ============================================================

def analyze_customer_churn(customer_performance):
    """Classify customers by inactivity and calculate churn metrics."""

    customer_churn = customer_performance.copy()

    customer_churn["churn_status"] = np.select(
        [
            customer_churn["days_since_last_order"] <= 90,
            customer_churn["days_since_last_order"] <= 180
        ],
        ["Active", "At Risk"],
        default="Churned"
    )

    churn_segment_metrics = (
        customer_churn.groupby("churn_status")
        .agg(
            number_of_customers=("total_revenue", "size"),
            total_revenue=("total_revenue", "sum"),
            total_profit=("total_profit", "sum"),
            average_recency=("days_since_last_order", "mean"),
            average_customer_revenue=("total_revenue", "mean")
        )
        .assign(
            customer_share_pct=lambda x:
                x["number_of_customers"]
                / x["number_of_customers"].sum() * 100,
            revenue_share_pct=lambda x:
                x["total_revenue"]
                / x["total_revenue"].sum() * 100,
            profit_margin_pct=lambda x:
                x["total_profit"] / x["total_revenue"] * 100
        )
        .sort_values("number_of_customers", ascending=False)
    )

    total_customers = len(customer_churn)
    churned_customers = (
        customer_churn["churn_status"] == "Churned"
    ).sum()

    churn_rate = (
        churned_customers / total_customers * 100
        if total_customers else np.nan
    )

    high_value_at_risk = (
        customer_churn[
            customer_churn["churn_status"].isin(["At Risk", "Churned"])
        ]
        .sort_values("total_revenue", ascending=False)
    )

    churn_summary = {
        "total_customers": total_customers,
        "churned_customers": int(churned_customers),
        "churn_rate_pct": churn_rate
    }

    return (
        customer_churn,
        churn_segment_metrics,
        high_value_at_risk,
        churn_summary
    )


# ============================================================
# 7. Customer Lifetime Value (CLV)
# ============================================================

def analyze_customer_lifetime_value(
    customer_performance,
    expected_remaining_lifetime=3
):
    """
    Estimate historical and simplified predictive CLV.

    Predictive CLV is an assumption-based estimate, not a
    probabilistic customer lifetime model.
    """

    customer_clv = customer_performance[
        [
            "number_of_orders",
            "total_revenue",
            "total_profit",
            "average_order_value",
            "customer_lifetime_days"
        ]
    ].copy()

    customer_clv["historical_clv"] = (
        customer_clv["total_profit"]
    )

    customer_clv["customer_lifetime_years"] = (
        customer_clv["customer_lifetime_days"] / 365
    )

    customer_clv["purchase_frequency_per_year"] = np.where(
        customer_clv["customer_lifetime_years"] > 0,
        (
            (customer_clv["number_of_orders"] - 1)
            / customer_clv["customer_lifetime_years"]
        ),
        np.nan
    )

    customer_clv["average_profit_per_order"] = (
        customer_clv["total_profit"]
        / customer_clv["number_of_orders"]
    )

    customer_clv["predicted_clv"] = (
        customer_clv["average_profit_per_order"]
        * customer_clv["purchase_frequency_per_year"]
        * expected_remaining_lifetime
    )

    top_clv_customers = customer_clv.sort_values(
        "predicted_clv",
        ascending=False
    )

    return customer_clv, top_clv_customers


# ============================================================
# 8. Descriptive Statistics and Statistical Tests
# ============================================================

def analyze_descriptive_statistics(df_sales):
    """Calculate descriptive statistics and test normality."""

    numeric_columns = [
        "orderrevenue",
        "ordercost",
        "orderprofit",
        "totalquantity"
    ]

    statistical_summary = (
        df_sales[numeric_columns]
        .agg([
            "count",
            "mean",
            "median",
            "std",
            "var",
            "min",
            "max",
            "skew",
            "kurt"
        ])
        .T
    )

    statistical_summary["range"] = (
        statistical_summary["max"] - statistical_summary["min"]
    )

    statistical_summary["coefficient_of_variation"] = (
        statistical_summary["std"] / statistical_summary["mean"]
    )

    normality_results = []

    for column in numeric_columns:
        data = df_sales[column].dropna()

        if 3 <= len(data) <= 5000:
            statistic, p_value = stats.shapiro(data)

            normality_results.append({
                "variable": column,
                "test": "Shapiro-Wilk",
                "statistic": statistic,
                "p_value": p_value,
                "result": (
                    "Reject H0"
                    if p_value < 0.05
                    else "Fail to Reject H0"
                )
            })

    normality_results = pd.DataFrame(normality_results)

    return statistical_summary, normality_results


def analyze_country_confidence_intervals(df_sales):
    """Calculate 95% confidence intervals for average revenue by country."""

    country_ci_results = []

    for country, group in df_sales.groupby("country"):
        data = group["orderrevenue"].dropna()

        n = len(data)

        if n < 2:
            continue

        mean = data.mean()
        sem = stats.sem(data)

        ci_lower, ci_upper = stats.t.interval(
            confidence=0.95,
            df=n - 1,
            loc=mean,
            scale=sem
        )

        country_ci_results.append({
            "country": country,
            "number_of_orders": n,
            "average_revenue": mean,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper
        })

    return (
        pd.DataFrame(country_ci_results)
        .sort_values("average_revenue", ascending=False)
        .reset_index(drop=True)
    )


# ============================================================
# 9. Time Series, Seasonality and Rolling Statistics
# ============================================================

def analyze_time_series(df_sales):
    """Analyze monthly performance, seasonality and moving averages."""

    monthly_ts = (
        df_sales.set_index("orderdate")
        .resample("MS")
        .agg(
            total_revenue=("orderrevenue", "sum"),
            total_profit=("orderprofit", "sum"),
            number_of_orders=("orderid", "nunique")
        )
    )

    monthly_seasonality = (
        monthly_ts.groupby(monthly_ts.index.month)
        .agg(
            average_revenue=("total_revenue", "mean"),
            average_profit=("total_profit", "mean"),
            average_orders=("number_of_orders", "mean")
        )
    )

    monthly_seasonality.index.name = "month"

    monthly_comparison = monthly_ts.pivot_table(
        index=monthly_ts.index.month,
        columns=monthly_ts.index.year,
        values="total_revenue",
        aggfunc="sum"
    )

    monthly_comparison.index.name = "month"

    monthly_ts["revenue_3m_avg"] = (
        monthly_ts["total_revenue"].rolling(window=3).mean()
    )

    monthly_ts["revenue_6m_avg"] = (
        monthly_ts["total_revenue"].rolling(window=6).mean()
    )

    monthly_ts["revenue_3m_std"] = (
        monthly_ts["total_revenue"].rolling(window=3).std()
    )

    return monthly_ts, monthly_seasonality, monthly_comparison

# ============================================================
# 10. Main Execution
# ============================================================

def main():
    """Run the main analytical workflow."""

    df_sales = extract_sales_data()
    df_order = extract_order_item_level_data()

    monthly_performance = analyze_sales_trends(df_sales)

    pareto_df, pareto_summary = analyze_revenue_pareto(df_sales)

    country_performance = analyze_country_performance(df_sales)

    product_performance, abc_metrics = (
        analyze_product_performance(df_order)
    )

    customer_performance, customer_segment_metrics = (
        analyze_customer_performance(df_sales)
    )

    (
        purchase_metrics,
        frequent_customers,
        inactive_customers,
        one_time_customers,
        purchase_interval_stats
    ) = analyze_purchase_frequency(
        df_sales,
        customer_performance
    )

    rfm, rfm_segment_metrics = analyze_rfm(
        customer_performance
    )

    cohort_data, cohort_pivot, retention_matrix = (
        analyze_cohort_retention(df_sales)
    )

    (
        customer_churn,
        churn_segment_metrics,
        high_value_at_risk,
        churn_summary
    ) = analyze_customer_churn(customer_performance)

    customer_clv, top_clv_customers = (
        analyze_customer_lifetime_value(customer_performance)
    )

    statistical_summary, normality_results = (
        analyze_descriptive_statistics(df_sales)
    )

    country_ci_results = analyze_country_confidence_intervals(
        df_sales
    )

    monthly_ts, monthly_seasonality, monthly_comparison = (
        analyze_time_series(df_sales)
    )

    print("Monthly Performance:")
    print(monthly_performance.tail())

    print("\nCountry Performance:")
    print(country_performance.head())

    print("\nProduct ABC Metrics:")
    print(abc_metrics)

    print("\nCustomer Segment Metrics:")
    print(customer_segment_metrics)

    print("\nRFM Segment Metrics:")
    print(rfm_segment_metrics)

    print("\nChurn Summary:")
    print(churn_summary)

    print("\nDescriptive Statistics:")
    print(statistical_summary)

    print("\nNormality Test Results:")
    print(normality_results)

    return {
        "df_sales": df_sales,
        "df_order": df_order,
        "monthly_performance": monthly_performance,
        "pareto_df": pareto_df,
        "pareto_summary": pareto_summary,
        "country_performance": country_performance,
        "product_performance": product_performance,
        "abc_metrics": abc_metrics,
        "customer_performance": customer_performance,
        "customer_segment_metrics": customer_segment_metrics,
        "purchase_metrics": purchase_metrics,
        "rfm": rfm,
        "rfm_segment_metrics": rfm_segment_metrics,
        "cohort_data": cohort_data,
        "cohort_pivot": cohort_pivot,
        "retention_matrix": retention_matrix,
        "churn_summary": churn_summary,
        "customer_churn": customer_churn,
        "churn_segment_metrics": churn_segment_metrics,
        "high_value_at_risk": high_value_at_risk,
        "customer_clv": customer_clv,
        "top_clv_customers": top_clv_customers,
        "statistical_summary": statistical_summary,
        "normality_results": normality_results,
        "country_ci_results": country_ci_results,
        "monthly_ts": monthly_ts,
        "monthly_seasonality": monthly_seasonality,
        "monthly_comparison": monthly_comparison
    }

if __name__ == "__main__":
    results = main()
