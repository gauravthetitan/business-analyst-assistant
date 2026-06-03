"""
Generates sample_data.csv with realistic synthetic sales data.
Run once: python generate_sample.py
Deterministic (seeded) so the file is stable across regenerations.
"""

import random
from datetime import date, timedelta
from pathlib import Path

random.seed(42)

REGIONS = ["North", "South", "East", "West"]
PRODUCTS = ["Widget A", "Widget B", "Gadget X", "Gadget Y"]

# Base price & unit count per product; profit is derived as a margin
PRODUCT_PROFILE = {
    "Widget A": {"price": 49.99, "units_mean": 38, "units_sd": 8,  "margin": 0.22},
    "Widget B": {"price": 79.99, "units_mean": 24, "units_sd": 6,  "margin": 0.28},
    "Gadget X": {"price": 129.99, "units_mean": 12, "units_sd": 4, "margin": 0.35},
    "Gadget Y": {"price": 199.99, "units_mean": 6,  "units_sd": 2, "margin": 0.42},
}

# Region multiplier (East/West are slightly stronger markets)
REGION_MULT = {"North": 0.95, "South": 1.00, "East": 1.15, "West": 1.10}

# Weekly seasonality: weekday dip, weekend spike (1=Mon, 7=Sun)
WEEKDAY_MULT = {1: 0.85, 2: 0.95, 3: 1.00, 4: 1.05, 5: 1.15, 6: 1.35, 7: 1.25}

# Long-run trend: 0.5% growth per week
def trend_factor(week_index: int) -> float:
    return 1.0 + 0.005 * week_index

start = date(2025, 1, 6)  # a Monday
rows = []

for day_offset in range(28):  # 4 weeks -> 28 daily rows
    current = start + timedelta(days=day_offset)
    week_index = day_offset // 7
    wd = current.isoweekday()
    for region in REGIONS:
        for product in PRODUCTS:
            prof = PRODUCT_PROFILE[product]
            base_units = random.gauss(prof["units_mean"], prof["units_sd"])
            base_units *= REGION_MULT[region] * WEEKDAY_MULT[wd] * trend_factor(week_index)
            base_units = max(1, round(base_units))

            unit_price = prof["price"]
            sales = round(base_units * unit_price, 2)
            profit = round(sales * prof["margin"], 2)
            rows.append((current.isoformat(), region, product, sales, base_units, profit))

# Inject 3 obvious anomalies: one huge sales day, one near-zero day, one loss
rows.append(("2025-02-03", "East",  "Gadget Y", 9999.00, 50,   500.00))  # sales spike (units decoupled)
rows.append(("2025-02-04", "North", "Widget A",    0.50,  1,   -20.00))  # promo / return
rows.append(("2025-02-05", "West",  "Gadget X",  450.00,  3,   -75.00))  # negative margin

# Stable, predictable sort: date asc, then region, then product
rows.sort(key=lambda r: (r[0], r[1], r[2]))

out = Path("sample_data.csv")
with out.open("w", encoding="utf-8", newline="") as f:
    f.write("date,region,product,sales,units,profit\n")
    for r in rows:
        f.write(",".join(str(v) for v in r) + "\n")

print(f"Wrote {len(rows)} rows to {out.resolve()}")
