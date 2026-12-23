<h1 align="center">Team Analytics Avengers</h1>

# Income Classification Using LightGBM

Supervised binary classification pipeline predicting whether an individual's annual income exceeds **$50,000** (`<=50K` vs `>50K`) using the U.S. Census Bureau Adult dataset and **LightGBM**.

## Project Structure
- `Income_Classification_LightGBM.ipynb` — Complete end-to-end Jupyter Notebook covering:
  1. Library imports & configuration
  2. Dataset loading (supports `.csv` and `.xlsx`, including sheets with a merged `"data"` title row)
  3. Missing value detection & mode/median imputation (`Workclass`, `Occupation`, `Country`)
  4. Exploratory Data Analysis (continuous skewness/correlations & categorical income breakdowns)
  5. Feature engineering (`Education` ↔ `Education-Num` alignment, native `category` encoding, stratified 80/20 split)
  6. Baseline `LGBMClassifier`
  7. Hyperparameter optimization via `RandomizedSearchCV`
  8. Fine-tuned `GridSearchCV` around the best randomized region
  9. Final evaluation (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, ROC Curves, Gain Feature Importances)
- `data/adult_income.csv` — Sample dataset extracted from the attached census table (199 rows). Replace with your full `.csv` or `.xlsx` file to train on the full dataset.
- `requirements.txt` — Python dependencies.

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Income_Classification_LightGBM.ipynb
```
