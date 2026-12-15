
-- ============================================
-- Data Quality and Validation Checks
-- ============================================

-- ============================================
-- 1. Table Row Counts
-- ============================================

SELECT 'Customers' AS TableName, COUNT(*) AS RowCount
FROM Customers

UNION ALL

SELECT 'Products', COUNT(*)
FROM Products

UNION ALL

SELECT 'Orders', COUNT(*)
FROM Orders

UNION ALL

SELECT 'OrderItems', COUNT(*)
FROM OrderItems;


-- ============================================
-- 2. NULL Value Checks
-- ============================================

SELECT *
FROM Customers
WHERE CustomerID IS NULL
   OR FirstName IS NULL
   OR Country IS NULL
   OR RegistrationDate IS NULL;


SELECT *
FROM Products
WHERE ProductID IS NULL
   OR ProductName IS NULL
   OR Category IS NULL;


SELECT *
FROM Orders
WHERE OrderID IS NULL
   OR CustomerID IS NULL
   OR OrderDate IS NULL
   OR Status IS NULL;


SELECT *
FROM OrderItems
WHERE OrderItemID IS NULL
   OR OrderID IS NULL
   OR ProductID IS NULL
   OR Quantity IS NULL
   OR UnitPrice IS NULL
   OR UnitCost IS NULL;


-- ============================================
-- 3. Duplicate Primary Key Checks
-- ============================================

SELECT CustomerID, COUNT(*) AS DuplicateCount
FROM Customers
GROUP BY CustomerID
HAVING COUNT(*) > 1;


SELECT ProductID, COUNT(*) AS DuplicateCount
FROM Products
GROUP BY ProductID
HAVING COUNT(*) > 1;


SELECT OrderID, COUNT(*) AS DuplicateCount
FROM Orders
GROUP BY OrderID
HAVING COUNT(*) > 1;


SELECT OrderItemID, COUNT(*) AS DuplicateCount
FROM OrderItems
GROUP BY OrderItemID
HAVING COUNT(*) > 1;


-- ============================================
-- 4. Foreign Key Integrity Checks
-- ============================================

-- Orders without a valid customer

SELECT o.*
FROM Orders o
LEFT JOIN Customers c
    ON o.CustomerID = c.CustomerID
WHERE c.CustomerID IS NULL;


-- OrderItems without a valid order

SELECT oi.*
FROM OrderItems oi
LEFT JOIN Orders o
    ON oi.OrderID = o.OrderID
WHERE o.OrderID IS NULL;


-- OrderItems without a valid product

SELECT oi.*
FROM OrderItems oi
LEFT JOIN Products p
    ON oi.ProductID = p.ProductID
WHERE p.ProductID IS NULL;


-- ============================================
-- 5. Invalid Business Values
-- ============================================

-- Invalid order statuses

SELECT *
FROM Orders
WHERE Status NOT IN (
    'Pending',
    'Completed',
    'Cancelled'
);


-- Invalid quantities and financial values

SELECT *
FROM OrderItems
WHERE Quantity <= 0
   OR UnitPrice < 0
   OR UnitCost < 0;


-- ============================================
-- 6. Financial Consistency Checks
-- ============================================

-- Validate line-level calculations

SELECT *
FROM vw_fact_order_items
WHERE LineRevenue <> Quantity * UnitPrice
   OR LineCost <> Quantity * UnitCost
   OR LineProfit <> LineRevenue - LineCost;


-- Validate order-level calculations

SELECT *
FROM vw_fact_sales
WHERE OrderProfit <> OrderRevenue - OrderCost;


-- ============================================
-- 7. Order Status Validation
-- ============================================

-- Count orders by status

SELECT
    Status,
    COUNT(*) AS TotalOrders
FROM Orders
GROUP BY Status
ORDER BY TotalOrders DESC;


-- Check orders without order items

SELECT o.*
FROM Orders o
LEFT JOIN OrderItems oi
    ON o.OrderID = oi.OrderID
WHERE oi.OrderID IS NULL;


-- ============================================
-- 8. Compare order-level revenue with aggregated line-level revenue
-- ============================================

WITH LineSales AS (
    SELECT
        OrderID,
        SUM(LineRevenue) AS TotalLineRevenue,
        SUM(LineCost) AS TotalLineCost,
        SUM(LineProfit) AS TotalLineProfit,
        SUM(Quantity) AS TotalLineQuantity
    FROM vw_fact_order_items
    GROUP BY OrderID
)

SELECT
    s.OrderID,
    s.OrderRevenue,
    l.TotalLineRevenue,
    s.OrderCost,
    l.TotalLineCost,
    s.OrderProfit,
    l.TotalLineProfit,
    s.TotalQuantity,
    l.TotalLineQuantity
FROM vw_fact_sales s
INNER JOIN LineSales l
    ON s.OrderID = l.OrderID
WHERE s.OrderRevenue <> l.TotalLineRevenue
   OR s.OrderCost <> l.TotalLineCost
   OR s.OrderProfit <> l.TotalLineProfit
   OR s.TotalQuantity <> l.TotalLineQuantity;
