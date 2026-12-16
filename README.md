# Clinic 2027 what-if app (Streamlit)

An interactive app that answers three questions for the clinic (synthetic course data) and shows which assumptions would change each answer:

1. **#1 Package:** promote the 6-visit $390 package in the slow months (summer, December), and to whom?
2. **#2 Referral:** which referral reward brings in referrals without giving away margin?
3. **#3 Move:** when does moving to the 3,000 sq ft unit next door pay off?

## What runs where

| Model | In the app | Source |
|---|---|---|
| NeuralProphet + SARIMAX 2027 forecast | precomputed (`data/forecast_2027.csv`) | Part 1 notebook |
| XGBoost package-buyer scores | precomputed (`data/package_scores_2027.csv`) | Part 2 notebook |
| SimPy realistic ceiling (82%) | default of the "booking ceiling" slider | Part 4 notebook |
| Monte Carlo of each package campaign | **live** | Part 2 logic |
| Monte Carlo of each referral reward | **live** | Part 3 logic |
| Linear program (HiGHS) of the best visit mix, by option | **live** | Part 4 logic |
| Demand sweep + Monte Carlo 5-year NPV of the move | **live** | Part 4 logic |

The app solves the LP with SciPy's built-in HiGHS solver, the same solver PuLP called in the notebook, so it doesn't need PuLP installed.

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Put it online (Streamlit Community Cloud, free)

1. Create a GitHub repository (it can be private) and upload everything in this folder, including the `data`, `assets` and `.streamlit` folders.
2. Go to https://share.streamlit.io, sign in with GitHub, and click **Create app**.
3. Pick the repository and branch, and set the main file path to `app.py`. Then click **Deploy**.
4. If the repository is private, the app stays private too. Share it with viewers by email from the app's **Share** button.

## Refresh the precomputed data after re-running the notebooks

Put the two clinic workbooks and `Clinic_2027_Forecast.xlsx` in `inputs/` and the Part 2 to 4 notebooks in `notebooks/`, then run:

```bash
pip install xgboost shap statsmodels simpy pulp highspy scikit-learn matplotlib nbformat openpyxl
python tools/precompute.py
```

The app itself only needs `data/`, so you can leave `inputs/` and `notebooks/` out of a public repository.
