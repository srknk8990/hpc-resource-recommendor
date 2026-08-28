import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# For EDA - Exploratory Data Analysis, 
# and we'll start with the data generator.

np.random.seed(42)

num_jobs = 10000

applications = np.random.choice(
    ["CFD", "WEATHER", "ML", "BIO", "GENOMICS"],
    size=num_jobs
)

input_size_gb = np.random.uniform(
    5, 500, num_jobs
)

mpi_processes = np.random.choice(
    [1, 2, 4, 8, 16, 32, 64],
    size=num_jobs
)

openmp_threads = np.random.choice(
    [1, 2, 4, 8, 16],
    size=num_jobs
)

cpu_cores = mpi_processes * openmp_threads

# Now we create a realistic memory requirement.

application_memory_factor = {
    "CFD": 1.2,
    "WEATHER": 1.5,
    "ML": 2.0,
    "BIO": 1.0,
    "GENOMICS": 1.3
}

memory_factor = np.array([
    application_memory_factor[app]
    for app in applications
])

noise = np.random.normal(
    0,
    10,
    num_jobs
)

peak_memory_gb = (
    input_size_gb * memory_factor
    + mpi_processes * 0.8
    + openmp_threads * 0.5
    + noise
)

peak_memory_gb = np.maximum(
    peak_memory_gb,
    2
)

# Now runtime:
runtime_minutes = (
    input_size_gb * 0.8
    + mpi_processes * 0.5
    + np.random.normal(0, 15, num_jobs)
)

runtime_minutes = np.maximum(
    runtime_minutes,
    1
)

#And create the DataFrame:

df = pd.DataFrame({
    "application": applications,
    "input_size_gb": input_size_gb,
    "mpi_processes": mpi_processes,
    "openmp_threads": openmp_threads,
    "cpu_cores": cpu_cores,
    "runtime_minutes": runtime_minutes,
    "peak_memory_gb": peak_memory_gb
})
# Pending -- Following Api needed for Data Preparation - EDA - For Further work

# print ("Showing Head now ... ")
# print(df.head())
# print ("Showing info now ... ")
# print(df.info())
# print ("Showing isnull now ... ")
# print(df.isnull().sum())
# print(df.describe())
# print(df.info())
# print("\nApplication Distribution:")
# print(df["application"].value_counts())

# print("\nCorrelation Matrix:")
# print(
#     df[
#         [
#             "input_size_gb",
#             "mpi_processes",
#             "openmp_threads",
#             "cpu_cores",
#             "runtime_minutes",
#             "peak_memory_gb"
#         ]
#     ].corr()
# )



# plt.figure(figsize=(8, 5))
# plt.scatter(
#     df["input_size_gb"],
#     df["peak_memory_gb"],
#     alpha=0.3
# )
# plt.xlabel("Input Size (GB)")
# plt.ylabel("Peak Memory (GB)")
# plt.title("Input Size vs Peak Memory")

# plt.show()

# print("\nAverage Peak Memory by Application:")

# print(
#     df.groupby("application")["peak_memory_gb"]
#       .mean()
#       .sort_values(ascending=False)
# )

# Create X and y

X = df[
    [
        "application",
        "input_size_gb",
        "mpi_processes",
        "openmp_threads",
        "cpu_cores"
    ]
]

y = df["peak_memory_gb"]

# print("\nFeatures:")
# print(X.head())

# print("\nTarget:")
# print(y.head())


X = pd.get_dummies(
    X,
    columns=["application"]
)

# print(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
print("Model Training in Progress ...")
model.fit(
    X_train,
    y_train
)



print("Model Prediction on Test Data in Progress ...")
y_pred = model.predict(X_test)
print(len(y_pred))
print("Model Prediction on Test Data Completed")

# Since num_jobs = 100000 (20% Training data)

print("\nActual vs Predicted Memory:")
print("-" * 75)

for i, (actual, predicted) in enumerate(zip(y_test, y_pred), start=1):

    error = predicted - actual
    absolute_error = abs(error)

    print(
        f"Job {i:4d} | "
        f"Actual: {actual:8.2f} GB | "
        f"Predicted: {predicted:8.2f} GB | "
        f"Error: {error:8.2f} GB"
    )


mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)

print("MAE:", mae)
print("RMSE:", rmse)
print("R²:", r2)

# Pending -- if needed At this point Write Automation here 
# if Metrics are upto mark then save model
# Accepted_mae=9
# if (mae < Accepted_mae):
model_dir="../models"
model_file="hpc_mem_model.pkl"
dir_path = Path(model_dir)
dir_path.mkdir(parents=True, exist_ok=True)
model_loc=model_dir+"/"+model_file
model_data = {
    "model": model,
    "feature_columns": list(X.columns)
}
print("Saving Model")
joblib.dump(
    model_data,
    model_loc
)
print(" Model Saved Successfully at "+model_loc)


#Step 9 — Find the Worst Predictions

results = pd.DataFrame({
    "actual_memory_gb": y_test.values,
    "predicted_memory_gb": y_pred
})

results["error_gb"] = (
    results["predicted_memory_gb"]
    - results["actual_memory_gb"]
)

results["absolute_error_gb"] = (
    results["error_gb"].abs()
)

print("\nWorst Predictions")
print("-" * 80)

print(
    results
    .sort_values(
        "absolute_error_gb",
        ascending=False
    )
    .head(10)
)

#Step 10 — Understand Under-Prediction vs Over-Prediction


under_predictions = results[
    results["predicted_memory_gb"]
    < results["actual_memory_gb"]
]

over_predictions = results[
    results["predicted_memory_gb"]
    >= results["actual_memory_gb"]
]

print("\nUnder-predictions:", len(under_predictions))
print("Over-predictions :", len(over_predictions))

under_prediction_rate = (
    len(under_predictions)
    / len(results)
) * 100

print(
    f"Under-prediction rate: "
    f"{under_prediction_rate:.2f}%"
)

#Step 11 — Feature Importance

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(
    ascending=False
)

print("\nFeature Importance")
print("-" * 50)
print(importance)

#Step 13 — Convert Prediction → Recommendation
# Step 14 — Create Our First Recommendation Function

def recommend_memory( predicted_memory, safety_factor=1.20):
    recommended_memory = (
        predicted_memory *
        safety_factor
    )
    return recommended_memory

predicted_memory = y_pred[0]

recommended_memory = recommend_memory(
    predicted_memory
)

print("\nResource Recommendation")
print("-" * 50)

print(
    f"Predicted Memory    : "
    f"{predicted_memory:.2f} GB"
)

print(
    f"Recommended Memory  : "
    f"{recommended_memory:.2f} GB"
)