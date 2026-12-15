# Retail Business Intelligence Project

An end-to-end retail analytics project built with PostgreSQL, Python, and Power BI.

The project uses a synthetic retail sales dataset to explore sales performance and customer behaviour. I built the workflow around a relational database, used SQL and Python for analysis, and brought the main results together in an interactive Power BI report.

> The dataset is synthetic and contains no real customer information.

## Project Goals

The analysis focuses on questions such as:

- How do revenue, costs, and profit change over time?
- Which products, customers, and countries contribute most to sales?
- How are products distributed across the ABC categories?
- Which customer groups emerge from RFM analysis?
- How does customer retention change across cohorts?
- What patterns can be observed in customer churn and customer lifetime value?

## Tools Used

| Tool | How it is used |
|---|---|
| PostgreSQL | Relational database and data storage |
| SQL | Data validation, views, aggregations, and business queries |
| Python | Data extraction, analysis, visualisation, and modelling |
| Pandas and NumPy | Data preparation and numerical operations |
| Matplotlib and Seaborn | Charts and exploratory visualisations |
| SciPy and Scikit-learn | Statistical methods and machine learning |
| Power BI | Interactive reporting and dashboards |
| Git and GitHub | Version control |

## Dashboard

The Power BI report is organised into four pages:

### Executive Overview

![Executive Overview](screenshots/01_executive_overview.jpg)

### Product Analysis

![Product Analysis](screenshots/02_product_analytics.jpg)

### Customer Analysis

![Customer Analysis](screenshots/03_customer_analytics.jpg)

### Sales Trends

![Sales Trends](screenshots/04_sales_trends.jpg)

The Power BI file is available in the `powerbi` directory.

## Project Structure

```text
Retail_BI_Project/
│
├── data/
│   └── customer_analytics.csv
│
├── database/
│   └── sql/
│       ├── 01_schema.sql
│       ├── 02_views.sql
│       ├── 03_analysis_queries.sql
│       ├── 04_functions_procedures.sql
│       └── 05_data_validation.sql
│
├── outputs/
│   └── charts/
│
├── powerbi/
│   └── Retail_Sales_Dashboard.pbix
│
├── python/
│   └── src/
│       ├── db.py
│       ├── extract_data.py
│       ├── data_quality.py
│       ├── analysis.py
│       ├── visualizations.py
│       ├── machine_learning.py
│       ├── test_connection.py
│       └── .env.example
│
├── screenshots/
│   ├── 01_executive_overview.jpg
│   ├── 02_product_analytics.jpg
│   ├── 03_customer_analytics.jpg
│   └── 04_sales_trends.jpg
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Data

The project uses synthetic retail data stored in PostgreSQL. The database contains four main tables:

- **Customers** — customer details and registration dates.
- **Products** — product names and categories.
- **Orders** — order dates, customers, and order statuses.
- **Order Items** — quantities, unit prices, and unit costs.

Views in PostgreSQL provide the datasets used in the Python analysis and Power BI report.

## SQL Work

The SQL scripts cover:

- Relational schema creation, including primary keys, foreign keys, and constraints.
- Views for sales and customer analysis.
- Aggregations and business analysis queries.
- Common table expressions and window functions.
- Stored functions and procedures.
- Data validation and consistency checks.

## Python Work

Python is used to extract data from PostgreSQL, check data quality, perform analysis, and prepare visualisations.

The analysis includes:

- Data quality checks.
- Revenue, cost, and profit analysis by period.
- Product, customer, and country performance.
- Pareto and ABC analysis.
- RFM customer segmentation.
- Purchase frequency and cohort retention analysis.
- Churn analysis and customer lifetime value.
- Statistical analysis and confidence intervals.
- Time-series trends and seasonality.
- Machine learning tasks related to customer analysis.

## Power BI Report

The report brings the main findings together in four pages. It includes:

- Revenue, cost, profit, and profitability measures.
- Sales trends and period comparisons.
- Product performance and ABC classification.
- Customer segmentation and churn analysis.
- Customer lifetime value and cohort retention.
- Interactive filters and visualisations.

## Running the Project

### Requirements

- Python 3.13
- PostgreSQL
- Power BI Desktop
- Git

### 1. Clone the repository

```bash
git clone https://github.com/hhooshiar/Retail_BI_Project.git
cd Retail_BI_Project
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Activate the environment using the command for your operating system.

### 3. Install Python packages

```bash
pip install -r requirements.txt
```

### 4. Configure the database connection

Create a `.env` file in `python/src/` using `python/src/.env.example` as a template. Add the connection details for your local PostgreSQL instance. Do not commit the `.env` file.

### 5. Create the database

Create a PostgreSQL database, then run the SQL scripts in `database/sql/` in numerical order.

### 6. Run the Python scripts

Run the scripts from the project root using the virtual environment. Configure the database connection before running the extraction and analysis steps.

### 7. Open the Power BI report

Open `powerbi/Retail_Sales_Dashboard.pbix` in Power BI Desktop. If needed, update the data source settings to point to your local PostgreSQL database.

## Skills Practised

- Relational database design and SQL
- Data extraction and preparation
- Data quality assessment
- Exploratory and statistical analysis
- Sales and customer analytics
- Customer segmentation
- Machine learning
- Data visualisation and Power BI reporting
- Git and GitHub

## About

**Hashem Hooshiar**  
Data Analyst | Statistics | Business Intelligence

[GitHub Profile](https://github.com/hhooshiar)
