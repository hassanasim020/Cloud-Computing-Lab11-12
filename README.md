# Cloud Computing Labs 11 and 12

## Lab 11: Data cleaning and preprocessing
The supplied notebook explores 53,940 diamonds, handles duplicates and invalid dimensions, and generates visualizations. The CSV is the ggplot2 Diamonds dataset packaged locally; Kaggle reference: https://www.kaggle.com/datasets/shivam2503/diamonds.

## Lab 12: Model building and training
`lab12_train.py` is a newly prepared supplementary regression example, not a recovered copy of the original Lab 12 submission. It uses the Lab 11 dataset, one-hot encoding and a random forest to predict price, and reports MAE, RMSE and R² on a held-out set.

## Run
Install `pip install -r requirements.txt`. Open `Cloud_Computing_ML_Lab.ipynb` in Jupyter or upload it to Google Colab and upload `diamonds.csv` when prompted. Run `python lab12_train.py` from the project directory.

The included Word report documents Lab 11 local execution.

## Original laboratory reports

The original supplied Lab 11 and Lab 12 reports are in `reports/`. The notebook and CSV are the recovered runnable Lab 11 package. The supplementary Lab 12 script and results are retained separately from the original Lab 12 report; the original Lab 12 notebook and Joblib model were not available in the supplied project archives.
