
-- =====================================================
-- 1. Generate customer sales report for a date range
-- =====================================================

CREATE OR REPLACE PROCEDURE GenerateCustomerSalesReport (
    IN p_start_date DATE,
    IN p_end_date DATE,
    IN p_report_period VARCHAR(50)
)

LANGUAGE plpgsql

AS $$

BEGIN

    -- 1. Validate input dates

    IF p_start_date IS NULL
       OR p_end_date IS NULL
       OR p_start_date >= p_end_date THEN

        RAISE EXCEPTION
            'Invalid date range. Start date must be earlier than end date.';

    END IF;


    -- 2. Recreate temporary report table

    DROP TABLE IF EXISTS pg_temp.TempCustomerSales;

    CREATE TEMP TABLE TempCustomerSales (
        CustomerID INT,
        FirstName VARCHAR(50),
        Country VARCHAR(50),

        TotalOrders BIGINT,
        TotalQuantity BIGINT,

        TotalRevenue NUMERIC,
        TotalCost NUMERIC,
        TotalProfit NUMERIC,

        AverageOrderValue NUMERIC,

        ReportPeriod VARCHAR(50)
    );


    -- 3. Generate customer sales report

    INSERT INTO TempCustomerSales (

        CustomerID,
        FirstName,
        Country,

        TotalOrders,
        TotalQuantity,

        TotalRevenue,
        TotalCost,
        TotalProfit,

        AverageOrderValue,

        ReportPeriod

    )

    SELECT

        c.CustomerID,
        c.FirstName,
        c.Country,

        COUNT(s.OrderID) AS TotalOrders,

        COALESCE(SUM(s.TotalQuantity), 0)
            AS TotalQuantity,

        COALESCE(SUM(s.OrderRevenue), 0)
            AS TotalRevenue,

        COALESCE(SUM(s.OrderCost), 0)
            AS TotalCost,

        COALESCE(SUM(s.OrderProfit), 0)
            AS TotalProfit,

        COALESCE(
            AVG(s.OrderRevenue),
            0
        ) AS AverageOrderValue,

        p_report_period AS ReportPeriod

    FROM Customers c

    LEFT JOIN vw_fact_sales s

        ON c.CustomerID = s.CustomerID

        AND s.OrderDate >= p_start_date

        AND s.OrderDate < p_end_date

    GROUP BY

        c.CustomerID,
        c.FirstName,
        c.Country;


    -- 4. Display execution information

    RAISE NOTICE
        'Customer sales report generated successfully.';

END;

$$;


-- =====================================================
-- 2. EXECUTION EXAMPLE
-- =====================================================

CALL GenerateCustomerSalesReport(
    DATE '2025-01-01',
    DATE '2025-04-01',
    'Q1-2025'
);


-- =====================================================
-- 3. DISPLAY REPORT
-- =====================================================

SELECT *

FROM TempCustomerSales

ORDER BY
    TotalRevenue DESC,
    CustomerID;
