
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy import stats


# ============================================================
# 1. Visualization Settings
# ============================================================

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="deep"
)

FIGURE_SIZE = (12, 6)
DPI = 300

# Project root / outputs / charts
CHARTS_DIR = (
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "charts"
)


# ============================================================
# 2. Helper Functions
# ============================================================

def style_axis(
    ax,
    title=None,
    xlabel=None,
    ylabel=None,
    rotation=0
):
    """Apply consistent formatting to an axis."""

    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11)

    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11)

    ax.tick_params(
        axis="x",
        rotation=rotation
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )


def finalize_figure(fig, filename, top=0.95):
    """
    Save a figure as a high-resolution PNG,
    display it, and release memory.
    """

    CHARTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout(
        rect=[0, 0, 1, top]
    )

    fig.savefig(
        CHARTS_DIR / filename,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


# ============================================================
# 3. Monthly Revenue and Profit
# ============================================================

def plot_monthly_revenue_profit(monthly_performance):

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.plot(
        monthly_performance["sales_month"],
        monthly_performance["total_revenue"],
        marker="o",
        linewidth=2,
        label="Revenue"
    )

    ax.plot(
        monthly_performance["sales_month"],
        monthly_performance["total_profit"],
        marker="s",
        linewidth=2,
        label="Profit"
    )

    style_axis(
        ax,
        title="Monthly Revenue and Profit",
        xlabel="Month",
        ylabel="Amount",
        rotation=45
    )

    ax.legend()

    finalize_figure(
        fig,
        "01_monthly_revenue_profit.png"
    )


# ============================================================
# 4. Monthly Order Volume
# ============================================================

def plot_monthly_orders(monthly_performance):

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.bar(
        monthly_performance["sales_month"],
        monthly_performance["number_of_orders"],
        width=20,
        label="Number of Orders"
    )

    style_axis(
        ax,
        title="Monthly Order Volume",
        xlabel="Month",
        ylabel="Number of Orders",
        rotation=45
    )

    ax.legend()

    finalize_figure(
        fig,
        "02_monthly_orders.png"
    )


# ============================================================
# 5. Country Performance
# ============================================================

def plot_country_performance(country_performance):

    revenue_df = country_performance.sort_values(
        "total_revenue",
        ascending=True
    )

    profit_df = country_performance.sort_values(
        "total_profit",
        ascending=True
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 7)
    )

    sns.barplot(
        data=revenue_df,
        x="total_revenue",
        y="country",
        ax=axes[0]
    )

    style_axis(
        axes[0],
        title="Total Revenue by Country",
        xlabel="Total Revenue",
        ylabel="Country"
    )

    sns.barplot(
        data=profit_df,
        x="total_profit",
        y="country",
        ax=axes[1]
    )

    style_axis(
        axes[1],
        title="Total Profit by Country",
        xlabel="Total Profit",
        ylabel="Country"
    )

    fig.suptitle(
        "Country Performance Analysis",
        fontsize=15,
        fontweight="bold"
    )

    finalize_figure(
        fig,
        "03_country_performance.png",
        top=0.90
    )


# ============================================================
# 6. Top 10 Products by Revenue
# ============================================================

def plot_top_10_products_revenue(product_performance):

    df = (
        product_performance
        .reset_index()
        .nlargest(10, "total_revenue")
        .sort_values("total_revenue", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.barplot(
        data=df,
        x="total_revenue",
        y="productname",
        ax=ax
    )

    style_axis(
        ax,
        title="Top 10 Products by Revenue",
        xlabel="Total Revenue",
        ylabel="Product"
    )

    finalize_figure(
        fig,
        "04_top_10_products_revenue.png"
    )


# ============================================================
# 7. ABC Product Analysis
# ============================================================

def plot_abc_analysis(abc_metrics):

    df = abc_metrics.reset_index()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6)
    )

    # Product share

    bars1 = axes[0].bar(
        df["abc_category"],
        df["product_share_pct"]
    )

    style_axis(
        axes[0],
        title="Product Distribution by ABC Category",
        xlabel="ABC Category",
        ylabel="Product Share (%)"
    )

    axes[0].bar_label(
        bars1,
        fmt="%.1f%%",
        padding=4
    )

    # Revenue share

    bars2 = axes[1].bar(
        df["abc_category"],
        df["revenue_share_pct"]
    )

    style_axis(
        axes[1],
        title="Revenue Contribution by ABC Category",
        xlabel="ABC Category",
        ylabel="Revenue Share (%)"
    )

    axes[1].bar_label(
        bars2,
        fmt="%.1f%%",
        padding=4
    )

    fig.suptitle(
        "ABC Product Classification Analysis",
        fontsize=15,
        fontweight="bold"
    )

    finalize_figure(
        fig,
        "05_abc_analysis.png",
        top=0.90
    )


# ============================================================
# 8. Product Revenue vs Profit
# ============================================================

def plot_product_revenue_vs_profit(product_performance):

    df = product_performance.reset_index().copy()

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.scatterplot(
        data=df,
        x="total_revenue",
        y="total_profit",
        hue="abc_category",
        size="total_quantity",
        sizes=(50, 250),
        alpha=0.75,
        ax=ax
    )

    top_products = df.nlargest(
        5,
        "total_revenue"
    )

    for _, row in top_products.iterrows():

        ax.annotate(
            row["productname"],
            (
                row["total_revenue"],
                row["total_profit"]
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    style_axis(
        ax,
        title="Product Revenue vs Profit Analysis",
        xlabel="Total Revenue",
        ylabel="Total Profit"
    )

    ax.legend(
        title="ABC Category",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    finalize_figure(
        fig,
        "06_product_revenue_vs_profit.png"
    )


# ============================================================
# 9. Top 10 Customers by Revenue
# ============================================================

def plot_top_10_customers_revenue(customer_performance):

    df = (
        customer_performance
        .reset_index()
        .nlargest(10, "total_revenue")
        .sort_values("total_revenue", ascending=True)
    )

    df["customer_label"] = (
        df["firstname"].astype(str)
        + " ("
        + df["customerid"].astype(str)
        + ")"
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    bars = ax.barh(
        df["customer_label"],
        df["total_revenue"]
    )

    ax.bar_label(
        bars,
        fmt="%.0f",
        padding=4
    )

    style_axis(
        ax,
        title="Top 10 Customers by Total Revenue",
        xlabel="Total Revenue",
        ylabel="Customer"
    )

    finalize_figure(
        fig,
        "07_top_10_customers_revenue.png"
    )


# ============================================================
# 10. Customer Segment Analysis
# ============================================================

def plot_customer_segment_analysis(customer_segment_metrics):

    df = customer_segment_metrics.reset_index()

    customers_df = df.sort_values(
        "number_of_customers",
        ascending=True
    )

    revenue_df = df.sort_values(
        "revenue_share_pct",
        ascending=True
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 7)
    )

    bars1 = axes[0].barh(
        customers_df["customer_segment"],
        customers_df["number_of_customers"]
    )

    style_axis(
        axes[0],
        title="Number of Customers by Segment",
        xlabel="Number of Customers",
        ylabel="Customer Segment"
    )

    axes[0].bar_label(
        bars1,
        fmt="%.0f",
        padding=4
    )

    bars2 = axes[1].barh(
        revenue_df["customer_segment"],
        revenue_df["revenue_share_pct"]
    )

    style_axis(
        axes[1],
        title="Revenue Share by Customer Segment",
        xlabel="Revenue Share (%)",
        ylabel="Customer Segment"
    )

    axes[1].bar_label(
        bars2,
        fmt="%.1f%%",
        padding=4
    )

    fig.suptitle(
        "Customer Segment Performance Analysis",
        fontsize=15,
        fontweight="bold"
    )

    finalize_figure(
        fig,
        "08_customer_segment_analysis.png",
        top=0.90
    )


# ============================================================
# 11. RFM Segment Distribution
# ============================================================

def plot_rfm_segment_analysis(rfm_segment_metrics):

    df = rfm_segment_metrics.reset_index()

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.barplot(
        data=df,
        x="customer_segment",
        y="number_of_customers",
        hue="customer_segment",
        legend=False,
        ax=ax
    )

    style_axis(
        ax,
        title="Customer Distribution by RFM Segment",
        xlabel="RFM Segment",
        ylabel="Number of Customers",
        rotation=30
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f",
            padding=3
        )

    finalize_figure(
        fig,
        "09_rfm_segment_distribution.png"
    )


# ============================================================
# 12. Customer Purchase Frequency
# ============================================================

def plot_customer_purchase_frequency(purchase_metrics):

    df = purchase_metrics.reset_index().copy()

    df = df.dropna(
        subset=["average_days_between_orders"]
    )

    df = (
        df.nlargest(10, "number_of_orders")
        .sort_values(
            "average_days_between_orders",
            ascending=True
        )
    )

    df["customer_label"] = (
        df["firstname"].astype(str)
        + " ("
        + df["customerid"].astype(str)
        + ")"
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    bars = ax.barh(
        df["customer_label"],
        df["average_days_between_orders"]
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=4
    )

    style_axis(
        ax,
        title="Average Days Between Orders - Top 10 Customers",
        xlabel="Average Days Between Orders",
        ylabel="Customer"
    )

    finalize_figure(
        fig,
        "10_customer_purchase_frequency.png"
    )


# ============================================================
# 13. Customer Cohort Retention
# ============================================================

def plot_cohort_retention(retention_matrix):

    fig, ax = plt.subplots(figsize=(16, 10))

    sns.heatmap(
        retention_matrix,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        mask=retention_matrix.isna(),
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={
            "label": "Retention Rate (%)"
        },
        ax=ax
    )

    style_axis(
        ax,
        title="Customer Cohort Retention Analysis",
        xlabel="Months Since First Purchase",
        ylabel="Customer Acquisition Cohort"
    )

    finalize_figure(
        fig,
        "11_cohort_retention.png"
    )


# ============================================================
# 14. Customer Churn Impact
# ============================================================

def plot_churn_impact(churn_segment_metrics):

    df = churn_segment_metrics.reset_index()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6)
    )

    # Customer count

    customer_df = df.sort_values(
        "number_of_customers",
        ascending=True
    )

    bars1 = axes[0].barh(
        customer_df["churn_status"],
        customer_df["number_of_customers"]
    )

    style_axis(
        axes[0],
        title="Customer Count by Churn Status",
        xlabel="Number of Customers",
        ylabel="Churn Status"
    )

    axes[0].bar_label(
        bars1,
        fmt="%.0f",
        padding=4
    )

    # Revenue share

    revenue_df = df.sort_values(
        "revenue_share_pct",
        ascending=True
    )

    bars2 = axes[1].barh(
        revenue_df["churn_status"],
        revenue_df["revenue_share_pct"]
    )

    style_axis(
        axes[1],
        title="Revenue Share by Churn Status",
        xlabel="Revenue Share (%)",
        ylabel="Churn Status"
    )

    axes[1].bar_label(
        bars2,
        fmt="%.1f%%",
        padding=4
    )

    fig.suptitle(
        "Customer Churn Impact Analysis",
        fontsize=15,
        fontweight="bold"
    )

    finalize_figure(
        fig,
        "12_churn_impact.png",
        top=0.90
    )


# ============================================================
# 15. High-Value Customers at Risk
# ============================================================

def plot_high_value_customers_at_risk(high_value_at_risk):

    df = (
        high_value_at_risk
        .reset_index()
        .sort_values(
            "total_revenue",
            ascending=False
        )
        .head(10)
        .sort_values(
            "total_revenue",
            ascending=True
        )
    )

    df["customer_name"] = (
        df["firstname"].astype(str)
        + " (ID: "
        + df["customerid"].astype(str)
        + ")"
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.barplot(
        data=df,
        x="total_revenue",
        y="customer_name",
        hue="churn_status",
        ax=ax
    )

    style_axis(
        ax,
        title="High-Value Customers at Risk or Churned",
        xlabel="Historical Total Revenue",
        ylabel="Customer"
    )

    finalize_figure(
        fig,
        "13_high_value_customers_at_risk.png"
    )


# ============================================================
# 16. Revenue Distribution
# ============================================================

def plot_revenue_distribution(df_sales):

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    sns.histplot(
        data=df_sales,
        x="orderrevenue",
        bins=30,
        kde=True,
        stat="density",
        ax=ax
    )

    style_axis(
        ax,
        title="Distribution of Order Revenue",
        xlabel="Order Revenue",
        ylabel="Density"
    )

    finalize_figure(
        fig,
        "14_revenue_distribution.png"
    )


# ============================================================
# 17. Correlation Heatmap
# ============================================================

def plot_correlation_heatmap(df_sales):

    correlation_columns = [
        "orderrevenue",
        "ordercost",
        "orderprofit",
        "totalquantity"
    ]

    correlation_matrix = df_sales[
        correlation_columns
    ].corr()

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        vmin=-1,
        vmax=1,
        ax=ax
    )

    ax.set_title(
        "Correlation Matrix of Sales Variables",
        fontsize=14,
        fontweight="bold"
    )

    finalize_figure(
        fig,
        "15_correlation_heatmap.png"
    )


# ============================================================
# 18. Monthly Revenue Trend and Moving Averages
# ============================================================

def plot_monthly_revenue_trend(monthly_ts):

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        monthly_ts.index,
        monthly_ts["total_revenue"],
        label="Monthly Revenue",
        marker="o",
        alpha=0.6
    )

    ax.plot(
        monthly_ts.index,
        monthly_ts["revenue_3m_avg"],
        label="3-Month Moving Average",
        linewidth=2
    )

    ax.plot(
        monthly_ts.index,
        monthly_ts["revenue_6m_avg"],
        label="6-Month Moving Average",
        linewidth=2
    )

    style_axis(
        ax,
        title="Monthly Revenue Trend and Moving Averages",
        xlabel="Date",
        ylabel="Revenue",
        rotation=45
    )

    ax.legend()

    finalize_figure(
        fig,
        "16_monthly_revenue_trend.png"
    )


# ============================================================
# 19. Monthly Seasonality
# ============================================================

def plot_monthly_seasonality(monthly_seasonality):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 12)
    )

    months = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    # Average revenue

    axes[0].plot(
        monthly_seasonality.index,
        monthly_seasonality["average_revenue"],
        marker="o",
        linewidth=2
    )

    style_axis(
        axes[0],
        title="Average Monthly Revenue",
        xlabel="Month",
        ylabel="Revenue"
    )

    # Average profit

    axes[1].plot(
        monthly_seasonality.index,
        monthly_seasonality["average_profit"],
        marker="o",
        linewidth=2
    )

    style_axis(
        axes[1],
        title="Average Monthly Profit",
        xlabel="Month",
        ylabel="Profit"
    )

    # Average orders

    axes[2].plot(
        monthly_seasonality.index,
        monthly_seasonality["average_orders"],
        marker="o",
        linewidth=2
    )

    style_axis(
        axes[2],
        title="Average Monthly Orders",
        xlabel="Month",
        ylabel="Number of Orders"
    )

    for ax in axes:
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(months)

    fig.suptitle(
        "Monthly Seasonality Analysis",
        fontsize=15,
        fontweight="bold"
    )

    finalize_figure(
        fig,
        "17_monthly_seasonality.png",
        top=0.94
    )


# ============================================================
# 20. Supplementary Visualization Functions
# ============================================================
# These functions are available for additional analysis.
# They are not executed automatically by main().


def plot_product_revenue_pareto(product_performance):

    df = (
        product_performance
        .reset_index()
        .sort_values(
            "total_revenue",
            ascending=False
        )
        .reset_index(drop=True)
    )

    df["cumulative_revenue_pct"] = (
        df["total_revenue"].cumsum()
        / df["total_revenue"].sum()
        * 100
    )

    fig, ax1 = plt.subplots(figsize=(14, 7))

    ax1.bar(
        range(len(df)),
        df["total_revenue"],
        alpha=0.7,
        label="Product Revenue"
    )

    ax1.set_xlabel("Products (Ranked by Revenue)")
    ax1.set_ylabel("Total Revenue")
    ax1.set_title("Product Revenue Pareto Analysis")

    ax2 = ax1.twinx()

    ax2.plot(
        range(len(df)),
        df["cumulative_revenue_pct"],
        marker="o",
        linewidth=2,
        label="Cumulative Revenue Share"
    )

    ax2.axhline(
        80,
        linestyle="--",
        alpha=0.7,
        label="80% Revenue Threshold"
    )

    ax2.set_ylabel("Cumulative Revenue (%)")
    ax2.set_ylim(0, 110)

    ax1.set_xticks(range(len(df)))
    ax1.set_xticklabels(
        df["productname"],
        rotation=75,
        ha="right"
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right"
    )

    finalize_figure(
        fig,
        "supplementary_product_revenue_pareto.png"
    )


def plot_top_10_customers_clv(customer_clv):

    df = (
        customer_clv
        .reset_index()
        .nlargest(10, "predicted_clv")
        .sort_values("predicted_clv", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    bars = ax.barh(
        df["firstname"],
        df["predicted_clv"]
    )

    ax.bar_label(
        bars,
        fmt="%.0f",
        padding=4
    )

    style_axis(
        ax,
        title="Top 10 Customers by Estimated Lifetime Value",
        xlabel="Estimated Customer Lifetime Value",
        ylabel="Customer"
    )

    finalize_figure(
        fig,
        "supplementary_top_10_customers_clv.png"
    )


def plot_qq_plots(df_sales):

    variables = [
        "orderrevenue",
        "ordercost",
        "orderprofit",
        "totalquantity"
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10)
    )

    axes = axes.flatten()

    for ax, variable in zip(axes, variables):

        stats.probplot(
            df_sales[variable].dropna(),
            dist="norm",
            plot=ax
        )

        ax.set_title(f"Q-Q Plot: {variable}")
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Sample Quantiles")

    fig.suptitle(
        "Normality Assessment Using Q-Q Plots",
        fontsize=14,
        fontweight="bold"
    )

    finalize_figure(
        fig,
        "supplementary_qq_plots.png",
        top=0.92
    )


def plot_country_revenue_confidence_intervals(country_ci_results):

    df = country_ci_results.sort_values(
        "average_revenue",
        ascending=True
    ).copy()

    lower_error = (
        df["average_revenue"] - df["ci_lower"]
    )

    upper_error = (
        df["ci_upper"] - df["average_revenue"]
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.errorbar(
        x=df["average_revenue"],
        y=df["country"],
        xerr=[lower_error, upper_error],
        fmt="o",
        capsize=5,
        markersize=6
    )

    style_axis(
        ax,
        title="Average Order Revenue by Country with Confidence Intervals",
        xlabel="Average Order Revenue",
        ylabel="Country"
    )

    finalize_figure(
        fig,
        "supplementary_country_revenue_confidence_intervals.png"
    )


def plot_monthly_revenue_comparison(monthly_comparison):

    fig, ax = plt.subplots(figsize=(12, 6))

    for year in monthly_comparison.columns:

        ax.plot(
            monthly_comparison.index,
            monthly_comparison[year],
            marker="o",
            linewidth=2,
            label=str(year)
        )

    months = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(months)

    style_axis(
        ax,
        title="Monthly Revenue Comparison Across Years",
        xlabel="Month",
        ylabel="Revenue"
    )

    ax.legend(title="Year")

    finalize_figure(
        fig,
        "supplementary_monthly_revenue_comparison.png"
    )


def plot_revenue_rolling_volatility(monthly_ts):

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        monthly_ts.index,
        monthly_ts["revenue_3m_std"],
        marker="o",
        linewidth=2,
        label="3-Month Rolling Standard Deviation"
    )

    style_axis(
        ax,
        title="Monthly Revenue Volatility (3-Month Rolling)",
        xlabel="Date",
        ylabel="Revenue Standard Deviation",
        rotation=45
    )

    ax.legend()

    finalize_figure(
        fig,
        "supplementary_revenue_rolling_volatility.png"
    )


def plot_monthly_revenue(monthly_performance):

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.plot(
        monthly_performance["sales_month"],
        monthly_performance["total_revenue"],
        marker="o",
        linewidth=2,
        label="Monthly Revenue"
    )

    style_axis(
        ax,
        title="Monthly Revenue Trend",
        xlabel="Month",
        ylabel="Revenue",
        rotation=45
    )

    ax.legend()

    finalize_figure(
        fig,
        "supplementary_monthly_revenue.png"
    )


def plot_revenue_and_aov(monthly_performance):

    fig, ax1 = plt.subplots(figsize=FIGURE_SIZE)

    ax1.plot(
        monthly_performance["sales_month"],
        monthly_performance["total_revenue"],
        marker="o",
        label="Revenue"
    )

    ax1.set_xlabel("Month")
    ax1.set_ylabel("Revenue")

    ax2 = ax1.twinx()

    ax2.plot(
        monthly_performance["sales_month"],
        monthly_performance["average_order_value"],
        marker="s",
        linestyle="--",
        label="Average Order Value"
    )

    ax2.set_ylabel("Average Order Value")

    ax1.set_title(
        "Monthly Revenue and Average Order Value"
    )

    ax1.tick_params(
        axis="x",
        rotation=45
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper left"
    )

    ax1.grid(alpha=0.3)

    finalize_figure(
        fig,
        "supplementary_revenue_and_aov.png"
    )


def plot_country_revenue_share(country_performance):

    df = country_performance.sort_values(
        "revenue_share_pct",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        df["country"],
        df["revenue_share_pct"]
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=4
    )

    style_axis(
        ax,
        title="Revenue Share by Country",
        xlabel="Revenue Share (%)",
        ylabel="Country"
    )

    finalize_figure(
        fig,
        "supplementary_country_revenue_share.png"
    )


# ============================================================
# 21. Main Visualization Execution
# ============================================================

def main():
    """Run the analytical workflow and generate main visualizations."""

    from analysis import main as run_analysis

    results = run_analysis()

    # Extract required analytical results

    monthly_performance = results["monthly_performance"]
    country_performance = results["country_performance"]
    product_performance = results["product_performance"]
    abc_metrics = results["abc_metrics"]
    customer_performance = results["customer_performance"]
    customer_segment_metrics = results["customer_segment_metrics"]
    rfm_segment_metrics = results["rfm_segment_metrics"]
    purchase_metrics = results["purchase_metrics"]
    retention_matrix = results["retention_matrix"]
    churn_segment_metrics = results["churn_segment_metrics"]
    high_value_at_risk = results["high_value_at_risk"]
    df_sales = results["df_sales"]
    monthly_ts = results["monthly_ts"]
    monthly_seasonality = results["monthly_seasonality"]

    # 1. Sales Analysis

    plot_monthly_revenue_profit(monthly_performance)
    plot_monthly_orders(monthly_performance)

    # 2. Country Analysis

    plot_country_performance(country_performance)

    # 3. Product Analysis

    plot_top_10_products_revenue(product_performance)
    plot_abc_analysis(abc_metrics)
    plot_product_revenue_vs_profit(product_performance)

    # 4. Customer Analysis

    plot_top_10_customers_revenue(customer_performance)
    plot_customer_segment_analysis(customer_segment_metrics)
    plot_rfm_segment_analysis(rfm_segment_metrics)
    plot_customer_purchase_frequency(purchase_metrics)

    # 5. Customer Retention Analysis

    plot_cohort_retention(retention_matrix)

    # 6. Customer Churn Analysis

    plot_churn_impact(churn_segment_metrics)
    plot_high_value_customers_at_risk(high_value_at_risk)

    # 7. Statistical Analysis

    plot_revenue_distribution(df_sales)
    plot_correlation_heatmap(df_sales)

    # 8. Time Series and Seasonality

    plot_monthly_revenue_trend(monthly_ts)
    plot_monthly_seasonality(monthly_seasonality)

    print("\nAll main visualizations were generated successfully.")
    print(f"Charts saved to: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
