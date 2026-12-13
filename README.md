# Smart Canteen Food Waste Planner (Spice Studio theme)

## Run (Windows PowerShell, VS Code terminal)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

## Pages
1. Dashboard: totals, daily movement, waste by item
2. Tomorrow's plan: quantity to cook, range, event toggle, manager override
3. Cost simulator: 3 policies, waste vs lost-sales cost
4. Data health: Prepared = Sold + Leftover, sold-out (censored) days, surprising day
5. Model check: Random Forest vs 7-day average
6. Project map: requirement -> where it is shown

## 3-minute demo order
1. Dashboard: "This is our canteen history."
2. Data health: show red sold-out marks (AT-01).
3. Tomorrow's plan: flip event toggle (AT-02), then change an override.
4. Sidebar: move Shortage penalty slider, quantity changes (AT-03). Move Perishability slider (CP-5).
5. Cost simulator: show rupees saved. Model check: show model beats baseline.

## Data
`data/sample_canteen.json` is synthetic (computer-generated). Say so in your report.
Upload schema: service_date, meal_slot, item_id, units_prepared, units_sold, leftover_units, price_band, event_flag, day_type
Optional: stockout_flag, unit_cost, selling_price, shortage_penalty
