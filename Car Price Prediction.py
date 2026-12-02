
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
    GridSearchCV,
    learning_curve
)

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge, Lasso

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

from xgboost import XGBRegressor


# ======================================================
# INITIAL SETTINGS
# ======================================================

sns.set_style("whitegrid")

RANDOM_STATE = 42
CURRENT_YEAR = 2026

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "car_price_model.pkl"


# ======================================================
# 1. LOAD AND EXPLORE DATASET
# ======================================================

df = pd.read_csv(BASE_DIR / "car data.csv")

print("\nDataset Shape:", df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Description:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())


# Remove duplicate records

df = df.drop_duplicates().reset_index(drop=True)


# Handle missing values

df = df.dropna().reset_index(drop=True)

print("\nDataset Shape After Cleaning:", df.shape)


# ======================================================
# 2. FEATURE ENGINEERING
# ======================================================

# Calculate car age

df["Car_Age"] = CURRENT_YEAR - df["Year"]


# Calculate yearly usage

df["Kms_Per_Year"] = (
    df["Kms_Driven"] / df["Car_Age"].replace(0, 1)
)


# Remove original columns not required for training

df = df.drop(columns=["Year"])


print("\nEngineered Features:")
print(df.head())


# ======================================================
# 3. LOG TRANSFORMATION OF TARGET
# ======================================================

# Selling_Price is the target variable

df["Selling_Price_Log"] = np.log1p(df["Selling_Price"])


# ======================================================
# 4. VISUAL EXPLORATION
# ======================================================

numeric_df = df.select_dtypes(include=[np.number])

# Correlation heatmap

plt.figure(figsize=(11, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(BASE_DIR / "correlation_heatmap.png", dpi=120)
plt.close()


# Selling price distribution

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.histplot(
    df["Selling_Price"],
    kde=True,
    ax=axes[0]
)

axes[0].set_title("Selling Price - Original")


sns.histplot(
    df["Selling_Price_Log"],
    kde=True,
    ax=axes[1]
)

axes[1].set_title("Selling Price - Log Transformed")

plt.tight_layout()

plt.savefig(BASE_DIR / "price_distribution.png", dpi=120)
plt.close()


# ======================================================
# 5. TRAIN TEST SPLIT
# ======================================================

target_col = "Selling_Price_Log"

drop_cols = [
    "Selling_Price",
    "Selling_Price_Log"
]

X = df.drop(columns=drop_cols)

y = df[target_col]


# Identify numerical and categorical features

numeric_features = X.select_dtypes(
    include=[np.number]
).columns.tolist()


categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()


print("\nNumerical Features:", numeric_features)

print("\nCategorical Features:", categorical_features)


# Split dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE
)


print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ======================================================
# 6. PREPROCESSING PIPELINE
# ======================================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            StandardScaler(),
            numeric_features
        ),

        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )

    ]

)


# ======================================================
# 7. CANDIDATE MACHINE LEARNING MODELS
# ======================================================

models = {

    "Linear Regression": LinearRegression(),

    "Ridge": Ridge(
        alpha=1.0,
        random_state=RANDOM_STATE
    ),

    "Lasso": Lasso(
        alpha=0.01,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        random_state=RANDOM_STATE
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        verbosity=0
    )

}


# ======================================================
# 8. K-FOLD CROSS VALIDATION
# ======================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


cv_results = []

print("\n" + "=" * 55)
print("5-FOLD CROSS VALIDATION")
print("=" * 55)


for name, model in models.items():

    pipe = Pipeline([

        ("prep", preprocessor),

        ("model", model)

    ])

    scores = cross_val_score(
        pipe,
        X_train,
        y_train,
        cv=kf,
        scoring="r2"
    )

    cv_results.append({

        "Model": name,

        "CV_R2_Mean": scores.mean(),

        "CV_R2_Std": scores.std()

    })

    print(
        f"{name:20s} "
        f"R2 = {scores.mean():.4f} "
        f"(+/- {scores.std():.4f})"
    )


# Rank models

cv_df = pd.DataFrame(cv_results)

cv_df = cv_df.sort_values(
    "CV_R2_Mean",
    ascending=False
)


print("\nRanked Models:")
print(cv_df)


best_model_name = cv_df.iloc[0]["Model"]

print("\nBest Model:", best_model_name)


# ======================================================
# 9. HYPERPARAMETER TUNING
# ======================================================

param_grids = {

    "Random Forest": {

        "model__n_estimators": [200, 300, 500],

        "model__max_depth": [4, 6, 8, None],

        "model__min_samples_leaf": [1, 2, 4]

    },

    "Gradient Boosting": {

        "model__n_estimators": [200, 300, 500],

        "model__learning_rate": [0.01, 0.05, 0.1],

        "model__max_depth": [2, 3, 4]

    },

    "XGBoost": {

        "model__n_estimators": [200, 300, 500],

        "model__learning_rate": [0.01, 0.05, 0.1],

        "model__max_depth": [3, 4, 5]

    },

    "Ridge": {

        "model__alpha": [0.1, 1.0, 10.0, 50.0]

    },

    "Lasso": {

        "model__alpha": [0.001, 0.01, 0.1, 1.0]

    },

    "Linear Regression": {}

}


best_pipe = Pipeline([

    ("prep", preprocessor),

    ("model", models[best_model_name])

])


grid = param_grids[best_model_name]


if grid:

    search = GridSearchCV(

        best_pipe,

        grid,

        cv=kf,

        scoring="r2",

        n_jobs=-1

    )

    search.fit(X_train, y_train)

    final_model = search.best_estimator_

    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest CV R2:", search.best_score_)

else:

    best_pipe.fit(X_train, y_train)

    final_model = best_pipe


# ======================================================
# 10. FINAL MODEL EVALUATION
# ======================================================

y_pred_log = final_model.predict(X_test)


# Convert predictions back to original price scale

y_test_actual = np.expm1(y_test)

y_pred_actual = np.expm1(y_pred_log)


r2 = r2_score(
    y_test_actual,
    y_pred_actual
)

rmse = np.sqrt(
    mean_squared_error(
        y_test_actual,
        y_pred_actual
    )
)

mae = mean_absolute_error(
    y_test_actual,
    y_pred_actual
)


print("\n" + "=" * 55)

print("FINAL MODEL:", best_model_name)

print("=" * 55)

print(f"Test R2 Score : {r2:.4f}")

print(f"Test RMSE     : {rmse:.3f} lakhs")

print(f"Test MAE      : {mae:.3f} lakhs")


# ======================================================
# 11. COMPARE ALL MODELS ON TEST DATA
# ======================================================

test_comparison = []


for name, model in models.items():

    pipe = Pipeline([

        ("prep", preprocessor),

        ("model", model)

    ])

    pipe.fit(X_train, y_train)

    preds_log = pipe.predict(X_test)

    preds_actual = np.expm1(preds_log)


    test_comparison.append({

        "Model": name,

        "R2": r2_score(
            y_test_actual,
            preds_actual
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_test_actual,
                preds_actual
            )
        ),

        "MAE": mean_absolute_error(
            y_test_actual,
            preds_actual
        )

    })


comparison_df = pd.DataFrame(test_comparison)

comparison_df = comparison_df.sort_values(
    "R2",
    ascending=False
)


comparison_df.to_csv(
    BASE_DIR / "model_comparison.csv",
    index=False
)


print("\nModel Comparison:")
print(comparison_df)


# Model comparison chart

plt.figure(figsize=(9, 5))

sns.barplot(
    data=comparison_df,
    x="R2",
    y="Model",
    hue="Model",
    legend=False,
    palette="viridis"
)

plt.title("Model Comparison - Test R2 Score")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "model_comparison_chart.png",
    dpi=120
)

plt.close()


# ======================================================
# 12. FEATURE IMPORTANCE
# ======================================================

try:

    all_feature_names = (
        final_model
        .named_steps["prep"]
        .get_feature_names_out()
    )

    importances = (
        final_model
        .named_steps["model"]
        .feature_importances_
    )

    imp_series = pd.Series(
        importances,
        index=all_feature_names
    ).sort_values(ascending=False)


    plt.figure(figsize=(9, 6))

    imp_series.head(15).plot(
        kind="bar",
        color="darkorange"
    )

    plt.title(
        f"Feature Importance ({best_model_name})"
    )

    plt.ylabel("Importance")

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "feature_importance.png",
        dpi=120
    )

    plt.close()

    print("\nTop Feature Importances:")
    print(imp_series.head(10))


except (AttributeError, KeyError, ValueError):

    print(
        "\nFeature importance unavailable "
        "for the selected model."
    )


# ======================================================
# 13. RESIDUAL ANALYSIS
# ======================================================

residuals = (
    y_test_actual.values - y_pred_actual
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)


axes[0].scatter(
    y_pred_actual,
    residuals,
    alpha=0.7
)

axes[0].axhline(
    0,
    color="red",
    linestyle="--"
)

axes[0].set_xlabel("Predicted Selling Price")

axes[0].set_ylabel("Residual (Actual - Predicted)")

axes[0].set_title("Residual Plot")


sns.histplot(
    residuals,
    kde=True,
    ax=axes[1]
)

axes[1].set_title("Residual Distribution")


plt.tight_layout()

plt.savefig(
    BASE_DIR / "residual_analysis.png",
    dpi=120
)

plt.close()


# ======================================================
# 14. ACTUAL VS PREDICTED
# ======================================================

plt.figure(figsize=(7, 7))


plt.scatter(
    y_test_actual,
    y_pred_actual,
    alpha=0.7
)


lims = [

    0,

    max(
        y_test_actual.max(),
        y_pred_actual.max()
    )

]


plt.plot(
    lims,
    lims,
    "k--",
    linewidth=1
)


plt.xlabel("Actual Selling Price (Lakhs)")

plt.ylabel("Predicted Selling Price (Lakhs)")

plt.title(
    f"Actual vs Predicted - {best_model_name}"
)


plt.tight_layout()

plt.savefig(
    BASE_DIR / "actual_vs_predicted.png",
    dpi=120
)

plt.close()


# ======================================================
# 15. LEARNING CURVE
# ======================================================

train_sizes, train_scores, val_scores = learning_curve(

    final_model,

    X_train,

    y_train,

    cv=kf,

    scoring="r2",

    train_sizes=np.linspace(0.2, 1.0, 5),

    shuffle=True,

    random_state=RANDOM_STATE

)


plt.figure(figsize=(8, 5))


plt.plot(
    train_sizes,
    train_scores.mean(axis=1),
    "o-",
    label="Training R2"
)


plt.plot(
    train_sizes,
    val_scores.mean(axis=1),
    "o-",
    label="Validation R2"
)


plt.xlabel("Training Set Size")

plt.ylabel("R2 Score")

plt.title(
    f"Learning Curve - {best_model_name}"
)

plt.legend()

plt.tight_layout()


plt.savefig(
    BASE_DIR / "learning_curve.png",
    dpi=120
)

plt.close()


# ======================================================
# 16. SAVE FINAL TRAINED MODEL
# ======================================================

joblib.dump(
    final_model,
    MODEL_PATH
)


print("\nFinal trained pipeline saved to:")
print(MODEL_PATH)


print("\nAll outputs saved:")

print(" - correlation_heatmap.png")

print(" - price_distribution.png")

print(" - model_comparison.csv")

print(" - model_comparison_chart.png")

print(" - feature_importance.png (if supported)")

print(" - residual_analysis.png")

print(" - actual_vs_predicted.png")

print(" - learning_curve.png")

print(" - car_price_model.pkl")


# ======================================================
# 17. PREDICT PRICE OF A NEW CAR
# ======================================================

def predict_new_car(
    car_name,
    present_price,
    kms_driven,
    fuel_type,
    seller_type,
    transmission,
    owner,
    car_age
):

    # Load saved model

    model = joblib.load(MODEL_PATH)


    # Calculate yearly usage

    kms_per_year = (
        kms_driven / max(car_age, 1)
    )


    # Prepare new car data

    new_row = pd.DataFrame([{

        "Car_Name": car_name,

        "Present_Price": present_price,

        "Kms_Driven": kms_driven,

        "Fuel_Type": fuel_type,

        "Seller_Type": seller_type,

        "Transmission": transmission,

        "Owner": owner,

        "Car_Age": car_age,

        "Kms_Per_Year": kms_per_year

    }])


    # Predict log-transformed price

    pred_log = model.predict(new_row)[0]


    # Convert back to actual price

    predicted_price = np.expm1(pred_log)


    return predicted_price


# ======================================================
# 18. EXAMPLE PREDICTION
# ======================================================

if __name__ == "__main__":

    example_price = predict_new_car(

        car_name="ciaz",

        present_price=9.85,

        kms_driven=6900,

        fuel_type="Petrol",

        seller_type="Dealer",

        transmission="Manual",

        owner=0,

        car_age=9

    )


    print("\n" + "=" * 50)

    print("CAR PRICE PREDICTION RESULT")

    print("=" * 50)

    print(
        f"Predicted Selling Price: "
        f"{example_price:.2f} lakhs"
    )

    print("=" * 50)
