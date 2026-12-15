
-- =====================================
-- 1. Customers Table
-- =====================================

CREATE TABLE Customers (
    CustomerID INTEGER PRIMARY KEY,
    FirstName VARCHAR(50) NOT NULL,
    Country VARCHAR(50) NOT NULL,
    RegistrationDate DATE NOT NULL
);

-- =====================================
-- 2. Products Table
-- =====================================

CREATE TABLE Products (
    ProductID INTEGER PRIMARY KEY,
    ProductName VARCHAR(50) NOT NULL,
    Category VARCHAR(50) NOT NULL
);

-- =====================================
-- 3. Orders Table
-- =====================================

CREATE TABLE Orders (
    OrderID INTEGER PRIMARY KEY,
    CustomerID INTEGER NOT NULL,
    OrderDate DATE NOT NULL,
    Status VARCHAR(20) NOT NULL,

    CONSTRAINT fk_orders_customers
        FOREIGN KEY (CustomerID)
        REFERENCES Customers(CustomerID),

    CONSTRAINT chk_orders_status
        CHECK (Status IN ('Pending', 'Completed', 'Cancelled'))
);

-- =====================================
-- 4. OrderItems Table
-- =====================================

CREATE TABLE OrderItems (
    OrderItemID INTEGER PRIMARY KEY,
    OrderID INTEGER NOT NULL,
    ProductID INTEGER NOT NULL,
    Quantity INTEGER NOT NULL,
    UnitPrice NUMERIC(12,2) NOT NULL,
    UnitCost NUMERIC(12,2) NOT NULL,

    CONSTRAINT fk_orderitems_orders
        FOREIGN KEY (OrderID)
        REFERENCES Orders(OrderID),

    CONSTRAINT fk_orderitems_products
        FOREIGN KEY (ProductID)
        REFERENCES Products(ProductID),

    CONSTRAINT chk_orderitems_quantity
        CHECK (Quantity > 0),

    CONSTRAINT chk_orderitems_unitprice
        CHECK (UnitPrice >= 0),

    CONSTRAINT chk_orderitems_unitcost
        CHECK (UnitCost >= 0)
);

-- =====================================
-- 5. Indexs
-- =====================================

CREATE INDEX idx_orders_customerid
    ON Orders(CustomerID);

CREATE INDEX idx_orderitems_orderid
    ON OrderItems(OrderID);

CREATE INDEX idx_orderitems_productid
    ON OrderItems(ProductID);