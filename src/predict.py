import joblib
import pandas as pd
import sys


model_dir="../models"
model_file="hpc_mem_model.pkl"
model_loc=model_dir+"/"+model_file

# Load trained model
model_data = joblib.load(model_loc)

model = model_data["model"]
feature_columns = model_data["feature_columns"]


def predict_memory(
    application,
    input_size_gb,
    mpi_processes,
    openmp_threads,
    cpu_cores
):

    # Create one new HPC job
    job = pd.DataFrame({
        "application": [application],
        "input_size_gb": [input_size_gb],
        "mpi_processes": [mpi_processes],
        "openmp_threads": [openmp_threads],
        "cpu_cores": [cpu_cores]
    })

    # Apply the SAME preprocessing used during training
    job = pd.get_dummies(
        job,
        columns=["application"]
    )

    # Make sure columns are exactly the same
    job = job.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict memory
    predicted_memory = model.predict(job)[0]

    return predicted_memory


memory = predict_memory(
    application=sys.argv[1],
    input_size_gb=sys.argv[2],
    mpi_processes=sys.argv[3],
    openmp_threads=sys.argv[4],
    cpu_cores=sys.argv[5]
)
print(f"Predicted Memory: {memory:.2f} GB")