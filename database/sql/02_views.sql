
-- =====================================
-- 1. vw_fact_sales View
-- =====================================

CREATE OR REPLACE VIEW vw_fact_sales AS

SELECT
    o.OrderID,
    o.CustomerID,
    o.OrderDate,

    SUM(oi.Quantity * oi.UnitPrice) AS OrderRevenue,
    SUM(oi.Quantity * oi.UnitCost) AS OrderCost,
    SUM(oi.Quantity * (oi.UnitPrice - oi.UnitCost)) AS OrderProfit,
    SUM(oi.Quantity) AS TotalQuantity,

    c.FirstName,
    c.Country

FROM Customers c

INNER JOIN Orders o
    ON c.CustomerID = o.CustomerID

INNER JOIN OrderItems oi
    ON o.OrderID = oi.OrderID

WHERE o.Status = 'Completed'

GROUP BY
    o.OrderID,
    o.CustomerID,
    o.OrderDate,
    c.FirstName,
    c.Country;

-- =====================================
-- 2. vw_fact_order_items View
-- =====================================

CREATE OR REPLACE VIEW vw_fact_order_items AS

SELECT
    o.OrderID,
    o.CustomerID,
    o.OrderDate,

    p.ProductID,
    p.ProductName,

    oi.Quantity,
    oi.UnitPrice,
    oi.UnitCost,

    oi.Quantity * oi.UnitPrice AS LineRevenue,
    oi.Quantity * oi.UnitCost AS LineCost,
    oi.Quantity * (oi.UnitPrice - oi.UnitCost) AS LineProfit,

    c.FirstName,
    c.Country

FROM Customers c

INNER JOIN Orders o
    ON c.CustomerID = o.CustomerID

INNER JOIN OrderItems oi
    ON o.OrderID = oi.OrderID

INNER JOIN Products p
    ON oi.ProductID = p.ProductID

WHERE o.Status = 'Completed';

-- =====================================
-- 3. vw_customer_summary View
-- =====================================

CREATE OR REPLACE VIEW vw_customer_summary AS

SELECT
    c.CustomerID,
    c.FirstName,
    c.Country,
    c.RegistrationDate,

    COUNT(s.OrderID) AS TotalOrders,

    COALESCE(SUM(s.OrderRevenue), 0) AS TotalRevenue,
    COALESCE(SUM(s.OrderCost), 0) AS TotalCost,
    COALESCE(SUM(s.OrderProfit), 0) AS TotalProfit,

    COALESCE(SUM(s.TotalQuantity), 0) AS TotalQuantity,

    COALESCE(AVG(s.OrderRevenue), 0) AS AverageOrderValue,

    MIN(s.OrderDate) AS FirstOrderDate,
    MAX(s.OrderDate) AS LastOrderDate

FROM Customers c

LEFT JOIN vw_fact_sales s
    ON c.CustomerID = s.CustomerID

GROUP BY
    c.CustomerID,
    c.FirstName,
    c.Country,
    c.RegistrationDate;