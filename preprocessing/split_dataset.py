import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/cnn_dataset.csv")

# Split
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

# Save
train_df.to_csv("data/train.csv", index=False)
val_df.to_csv("data/val.csv", index=False)

print("=" * 50)
print("Dataset Split Complete")
print("=" * 50)
print(f"Training Images   : {len(train_df)}")
print(f"Validation Images : {len(val_df)}")