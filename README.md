# House Price Prediction Model

This project uses Linear Regression to estimate house sale prices from the Kaggle House Prices dataset. The idea is to take the property details, prepare the data for a machine learning model, and compare the model's predictions with the actual sale prices.

## Dataset

The project uses the **House Prices - Advanced Regression Techniques** dataset from Kaggle.

Download the competition data and place the file named `train.csv` in the `dataset` folder:

`dataset/train.csv`

The training file contains property features and the target column, `SalePrice`. The script uses this column as the value it tries to predict.

## What the project does

The script in `src/train_model.py`:

- Loads the dataset using Pandas.
- Removes duplicate rows and rows where the target price is missing.
- Separates the property features from `SalePrice`.
- Removes the `Id` column because it is only an identifier.
- Fills missing numerical values with the median.
- Fills missing categorical values with the most frequent value.
- Converts categorical features into numeric columns using OneHotEncoder.
- Splits the data into training and testing sets.
- Trains a Linear Regression model.
- Predicts prices for the test split.
- Calculates the R² score, Mean Absolute Error and Root Mean Squared Error.
- Saves the predictions, evaluation metrics and an actual-versus-predicted plot.

The preprocessing steps are kept inside a Scikit-learn pipeline. This means the imputers and encoder are fitted using the training data rather than the test data.

## Libraries used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Project structure

```text
house-price-prediction-model/
├── dataset/
│   └── train.csv
├── src/
│   └── train_model.py
├── output/
│   ├── metrics.json
│   └── predictions.csv
├── visualizations/
│   └── actual_vs_predicted.png
├── requirements.txt
└── README.md
```

## How to run

1. Clone or download this repository.
2. Put the Kaggle `train.csv` file inside the `dataset` folder.
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the model from the project root:

   ```bash
   python src/train_model.py
   ```

## Understanding the evaluation

The R² score shows how much of the variation in house prices is explained by the model. A value closer to 1 generally indicates a better fit.

Mean Absolute Error (MAE) gives the average absolute difference between actual and predicted prices. Root Mean Squared Error (RMSE) gives more weight to larger prediction errors.

## Output files

After running the script:

- `output/predictions.csv` contains actual and predicted prices for the test split.
- `output/metrics.json` contains the R², MAE and RMSE values.
- `visualizations/actual_vs_predicted.png` compares actual prices with the model's predictions. Points closer to the dashed diagonal line indicate more accurate predictions.

This project is a basic regression exercise. The model is intended for learning and comparison, not for making real property valuations.
