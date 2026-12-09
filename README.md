# HouseholdIQ

Streamlit app that estimates a Filipino household's annual income from
demographic, housing and asset characteristics.

## Structure
- `app.py` — Streamlit entry point
- `householdiq/` — application package (config, schema, loaders, UI, views)
- `train_model.py` — trains the model and writes `artifacts/`
- `artifacts/` — model + metadata + comparison CSVs

## First-time setup
```bash
pip install -r requirements.txt
# Place Family-Income-and-Expenditure.csv in the project root
python train_model.py        # ~10–30 min → creates artifacts/
streamlit run app.py