-- Arif's sales database: a small, fictional extract of Ledgerline billing data.
CREATE TABLE customers (
  id INTEGER PRIMARY KEY,
  shop_name TEXT NOT NULL,
  city TEXT NOT NULL,
  plan TEXT NOT NULL CHECK (plan IN ('monthly', 'annual')),
  vat_code TEXT NOT NULL
);
CREATE TABLE invoices (
  id TEXT PRIMARY KEY,               -- INV-YYYY-NNNNN
  customer_id INTEGER NOT NULL REFERENCES customers(id),
  issued_on TEXT NOT NULL,           -- ISO date
  due_on TEXT NOT NULL,
  amount_bdt INTEGER NOT NULL,       -- subscription fee, whole taka
  vat_bdt INTEGER NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('paid', 'unpaid', 'void'))
);
CREATE TABLE payments (
  id INTEGER PRIMARY KEY,
  invoice_id TEXT NOT NULL REFERENCES invoices(id),
  paid_on TEXT NOT NULL,
  method TEXT NOT NULL CHECK (method IN ('bkash', 'nagad', 'rocket', 'card', 'bank')),
  amount_bdt INTEGER NOT NULL
);

INSERT INTO customers VALUES
 (1, 'Rahim Stores',        'Dhaka',      'monthly', 'VAT-7B'),
 (2, 'Chattala Traders',    'Chattogram', 'annual',  'VAT-7B'),
 (3, 'Surma Pharmacy',      'Sylhet',     'monthly', 'VAT-7B'),
 (4, 'Rupsha Fish Supply',  'Khulna',     'annual',  'VAT-7B'),
 (5, 'Shishu Seba Trust',   'Dhaka',      'annual',  'VAT-0X'),
 (6, 'Karnaphuli Hardware', 'Chattogram', 'monthly', 'VAT-7B'),
 (7, 'Padma Books',         'Dhaka',      'monthly', 'VAT-7B'),
 (8, 'Agrabad Electronics', 'Chattogram', 'monthly', 'VAT-7B');

INSERT INTO invoices VALUES
 ('INV-00101', 1, '2026-07-01', '2026-07-15',  1500,  225, 'paid'),
 ('INV-00102', 2, '2026-07-01', '2026-07-15', 15000, 2250, 'paid'),
 ('INV-00103', 3, '2026-07-01', '2026-07-15',  1500,  225, 'paid'),
 ('INV-00104', 4, '2026-07-02', '2026-07-16', 15000, 2250, 'paid'),
 ('INV-00105', 5, '2026-07-02', '2026-07-16', 12000,    0, 'paid'),
 ('INV-00106', 6, '2026-07-03', '2026-07-17',  1500,  225, 'unpaid'),
 ('INV-00107', 7, '2026-07-03', '2026-07-17',  1500,  225, 'paid'),
 ('INV-00108', 8, '2026-07-04', '2026-07-18',  1500,  225, 'void'),
 ('INV-00109', 8, '2026-07-04', '2026-07-18',  1500,  225, 'paid'),
 ('INV-00110', 1, '2026-08-01', '2026-08-15',  1500,  225, 'paid'),
 ('INV-00111', 3, '2026-08-01', '2026-08-15',  1500,  225, 'unpaid'),
 ('INV-00112', 6, '2026-08-02', '2026-08-16',  1500,  225, 'unpaid'),
 ('INV-00113', 7, '2026-08-02', '2026-08-16',  1500,  225, 'paid'),
 ('INV-00114', 8, '2026-08-03', '2026-08-17',  1500,  225, 'paid'),
 ('INV-00115', 1, '2026-09-01', '2026-09-15',  1500,  225, 'unpaid'),
 ('INV-00116', 3, '2026-09-01', '2026-09-15',  1500,  225, 'paid'),
 ('INV-00117', 6, '2026-09-02', '2026-09-16',  1500,  225, 'unpaid'),
 ('INV-00118', 7, '2026-09-02', '2026-09-16',  1500,  225, 'paid'),
 ('INV-00119', 8, '2026-09-03', '2026-09-17',  1500,  225, 'paid');

INSERT INTO payments VALUES
 (1, 'INV-00101', '2026-07-05', 'bkash',  1725),
 (2, 'INV-00102', '2026-07-10', 'bank',  17250),
 (3, 'INV-00103', '2026-07-06', 'nagad',  1725),
 (4, 'INV-00104', '2026-07-12', 'card',  17250),
 (5, 'INV-00105', '2026-07-09', 'bank',  12000),
 (6, 'INV-00107', '2026-07-08', 'bkash',  1725),
 (7, 'INV-00109', '2026-07-11', 'rocket', 1725),
 (8, 'INV-00110', '2026-08-04', 'bkash',  1725),
 (9, 'INV-00113', '2026-08-09', 'nagad',  1725),
 (10,'INV-00114', '2026-08-07', 'card',   1725),
 (11,'INV-00116', '2026-09-03', 'nagad',  1725),
 (12,'INV-00118', '2026-09-06', 'bkash',  1725),
 (13,'INV-00119', '2026-09-05', 'bkash',  1725);
