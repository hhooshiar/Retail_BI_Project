
-- =====================================================
-- 1. OVERALL SALES PERFORMANCE
-- =====================================================

SELECT
    COUNT(OrderID) AS NumberOfOrders,
    COUNT(DISTINCT CustomerID) AS NumberOfCustomers,

    SUM(OrderRevenue) AS TotalRevenue,
    SUM(OrderCost) AS TotalCost,
    SUM(OrderProfit) AS TotalProfit,

    SUM(TotalQuantity) AS TotalQuantity,

    ROUND(
        SUM(OrderRevenue) / NULLIF(COUNT(OrderID), 0),
        2
    ) AS AverageOrderValue,

    ROUND(
        SUM(OrderProfit) * 100.0
        / NULLIF(SUM(OrderRevenue), 0),
        2
    ) AS ProfitMarginPercent

FROM vw_fact_sales;


-- =====================================================
-- 2. MONTHLY SALES PERFORMANCE
-- =====================================================

WITH DateBounds AS (
    SELECT
        DATE_TRUNC('month', MIN(OrderDate)) AS StartMonth,
        DATE_TRUNC('month', MAX(OrderDate)) AS EndMonth
    FROM vw_fact_sales
),

CalendarMonths AS (
    SELECT
        GENERATE_SERIES(
            StartMonth,
            EndMonth,
            INTERVAL '1 month'
        )::DATE AS SalesMonth
    FROM DateBounds
),

MonthlySales AS (
    SELECT
        DATE_TRUNC('month', OrderDate)::DATE AS SalesMonth,

        SUM(OrderRevenue) AS TotalRevenue,
        SUM(OrderCost) AS TotalCost,
        SUM(OrderProfit) AS TotalProfit,

        COUNT(OrderID) AS NumberOfOrders,
        COUNT(DISTINCT CustomerID) AS NumberOfCustomers

    FROM vw_fact_sales

    GROUP BY DATE_TRUNC('month', OrderDate)
),

CompleteMonthlySales AS (
    SELECT
        cm.SalesMonth,

        COALESCE(ms.TotalRevenue, 0) AS TotalRevenue,
        COALESCE(ms.TotalCost, 0) AS TotalCost,
        COALESCE(ms.TotalProfit, 0) AS TotalProfit,

        COALESCE(ms.NumberOfOrders, 0) AS NumberOfOrders,
        COALESCE(ms.NumberOfCustomers, 0) AS NumberOfCustomers

    FROM CalendarMonths cm

    LEFT JOIN MonthlySales ms
        ON cm.SalesMonth = ms.SalesMonth
),

MonthlyAnalysis AS (
    SELECT
        *,

        LAG(TotalRevenue) OVER (
            ORDER BY SalesMonth
        ) AS PreviousMonthRevenue

    FROM CompleteMonthlySales
)

SELECT
    TO_CHAR(SalesMonth, 'YYYY-MM') AS SalesMonth,

    TotalRevenue,
    TotalCost,
    TotalProfit,

    NumberOfOrders,
    NumberOfCustomers,

    ROUND(
        TotalRevenue / NULLIF(NumberOfOrders, 0),
        2
    ) AS AverageOrderValue,

    PreviousMonthRevenue,

    ROUND(
        (TotalRevenue - PreviousMonthRevenue) * 100.0
        / NULLIF(PreviousMonthRevenue, 0),
        2
    ) AS MoMGrowthPercent

FROM MonthlyAnalysis

ORDER BY SalesMonth;


-- =====================================================
-- 3. YEARLY SALES PERFORMANCE
-- =====================================================

SELECT
    EXTRACT(YEAR FROM OrderDate)::INT AS SalesYear,

    COUNT(OrderID) AS NumberOfOrders,
    COUNT(DISTINCT CustomerID) AS NumberOfCustomers,

    SUM(OrderRevenue) AS TotalRevenue,
    SUM(OrderCost) AS TotalCost,
    SUM(OrderProfit) AS TotalProfit,

    ROUND(
        SUM(OrderRevenue) / NULLIF(COUNT(OrderID), 0),
        2
    ) AS AverageOrderValue,

    ROUND(
        SUM(OrderProfit) * 100.0
        / NULLIF(SUM(OrderRevenue), 0),
        2
    ) AS ProfitMarginPercent

FROM vw_fact_sales

GROUP BY EXTRACT(YEAR FROM OrderDate)

ORDER BY SalesYear;


-- =====================================================
-- 4. COUNTRY SALES PERFORMANCE
-- =====================================================

SELECT
    Country,

    COUNT(OrderID) AS NumberOfOrders,
    COUNT(DISTINCT CustomerID) AS NumberOfCustomers,

    SUM(OrderRevenue) AS TotalRevenue,
    SUM(OrderCost) AS TotalCost,
    SUM(OrderProfit) AS TotalProfit,

    ROUND(
        SUM(OrderRevenue) / NULLIF(COUNT(OrderID), 0),
        2
    ) AS AverageOrderValue,

    ROUND(
        SUM(OrderProfit) * 100.0
        / NULLIF(SUM(OrderRevenue), 0),
        2
    ) AS ProfitMarginPercent

FROM vw_fact_sales

GROUP BY Country

ORDER BY TotalRevenue DESC;


-- =====================================================
-- 5. PRODUCT PERFORMANCE ANALYSIS
-- =====================================================

SELECT
    ProductID,
    ProductName,

    SUM(Quantity) AS TotalQuantitySold,

    COUNT(DISTINCT OrderID) AS NumberOfOrders,

    SUM(LineRevenue) AS TotalRevenue,
    SUM(LineCost) AS TotalCost,
    SUM(LineProfit) AS TotalProfit,

    ROUND(
        SUM(LineRevenue) / NULLIF(SUM(Quantity), 0),
        2
    ) AS AverageSellingPrice,

    ROUND(
        SUM(LineProfit) * 100.0
        / NULLIF(SUM(LineRevenue), 0),
        2
    ) AS ProfitMarginPercent

FROM vw_fact_order_items

GROUP BY
    ProductID,
    ProductName

ORDER BY TotalRevenue DESC;


-- =====================================================
-- 6. PRODUCT CATEGORY PERFORMANCE
-- =====================================================

SELECT
    p.Category,

    SUM(oi.Quantity) AS TotalQuantitySold,

    COUNT(DISTINCT oi.OrderID) AS NumberOfOrders,

    SUM(oi.LineRevenue) AS TotalRevenue,
    SUM(oi.LineCost) AS TotalCost,
    SUM(oi.LineProfit) AS TotalProfit,

    ROUND(
        SUM(oi.LineProfit) * 100.0
        / NULLIF(SUM(oi.LineRevenue), 0),
        2
    ) AS ProfitMarginPercent

FROM vw_fact_order_items oi

INNER JOIN Products p
    ON oi.ProductID = p.ProductID

GROUP BY p.Category

ORDER BY TotalRevenue DESC;


-- =====================================================
-- 7. CUSTOMER PERFORMANCE ANALYSIS
-- =====================================================

SELECT
    CustomerID,
    FirstName,
    Country,

    TotalOrders,
    TotalQuantity,

    TotalRevenue,
    TotalCost,
    TotalProfit,

    AverageOrderValue,

    FirstOrderDate,
    LastOrderDate,

    DENSE_RANK() OVER (
        ORDER BY TotalRevenue DESC
    ) AS CustomerRevenueRank

FROM vw_customer_summary

ORDER BY
    TotalRevenue DESC,
    CustomerID;


-- =====================================================
-- 8. CUSTOMER PURCHASE RECENCY
-- =====================================================

WITH ReferenceDate AS (
    SELECT
        MAX(OrderDate) AS MaxOrderDate
    FROM vw_fact_sales
)

SELECT
    cs.CustomerID,
    cs.FirstName,
    cs.Country,

    cs.TotalOrders,
    cs.TotalRevenue,

    cs.LastOrderDate,

    rd.MaxOrderDate,

    rd.MaxOrderDate - cs.LastOrderDate
        AS DaysSinceLastOrder

FROM vw_customer_summary cs

CROSS JOIN ReferenceDate rd

ORDER BY
    DaysSinceLastOrder DESC NULLS FIRST;


-- =====================================================
-- 9. RFM ANALYSIS (Recency, Frequency, Monetary)
-- =====================================================

WITH ReferenceDate AS (
    SELECT
        MAX(OrderDate) AS ReferenceDate
    FROM vw_fact_sales
),

RFMBase AS (
    SELECT
        cs.CustomerID,
        cs.FirstName,
        cs.Country,

        rd.ReferenceDate - cs.LastOrderDate
            AS Recency,

        cs.TotalOrders AS Frequency,

        cs.TotalRevenue AS Monetary

    FROM vw_customer_summary cs

    CROSS JOIN ReferenceDate rd

    WHERE cs.TotalOrders > 0
),

RFMScoring AS (
    SELECT
        *,

        NTILE(5) OVER (
            ORDER BY Recency DESC, CustomerID
        ) AS RecencyScore,

        NTILE(5) OVER (
            ORDER BY Frequency ASC, CustomerID
        ) AS FrequencyScore,

        NTILE(5) OVER (
            ORDER BY Monetary ASC, CustomerID
        ) AS MonetaryScore

    FROM RFMBase
),

RFMFinal AS (
    SELECT
        *,

        RecencyScore
        + FrequencyScore
        + MonetaryScore AS RFMScore

    FROM RFMScoring
)

SELECT
    CustomerID,
    FirstName,
    Country,

    Recency,
    Frequency,
    Monetary,

    RecencyScore,
    FrequencyScore,
    MonetaryScore,

    RFMScore,

    CASE
        WHEN RFMScore BETWEEN 13 AND 15
            THEN 'Champions'

        WHEN RFMScore BETWEEN 10 AND 12
            THEN 'Loyal Customers'

        WHEN RFMScore BETWEEN 7 AND 9
            THEN 'Potential Loyalists'

        WHEN RFMScore BETWEEN 4 AND 6
            THEN 'At Risk'

        ELSE 'Needs Attention'
    END AS RFMCategory

FROM RFMFinal

ORDER BY
    RFMScore DESC,
    Monetary DESC;
