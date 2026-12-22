-- 007: budgets to the micro-rupee (the budget counters already are). numeric(14, 4) rounded
-- small budgets such as ₹0.00001 down to ₹0, which rejected every request.
alter table teams alter column budget_inr type numeric(16, 6);
