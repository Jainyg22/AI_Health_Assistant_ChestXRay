import pandas as pd
import os

# DATASET Name :  Indiana University Chest X-ray Dataset
# DATASET LINK : https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university

reports = pd.read_csv("data/indiana_reports.csv")
projections = pd.read_csv("data/indiana_projections.csv")

# Keep only frontal images for consistency
projections = projections[projections["projection"] == "Frontal"]

master = reports.merge(projections, on="uid", how="inner")

master["image_path"] = master["filename"].apply(
    lambda x: os.path.join("data", "images", x)
)

master.to_csv("data/master_dataset.csv", index=False)

print(master.head())
print(master.shape)