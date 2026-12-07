
import pandas as pd
import os
import re
from PIL import Image
from io import BytesIO

# 1. Load dataset
df = pd.read_parquet("test.parquet")

print("========== DATASET INFORMATION ==========")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Columns:", df.columns.tolist())

# 2. Disease categories
print("\n========== DISEASE CATEGORIES ==========")
print(df["label"].value_counts())
print("\nUnique categories:", df["label"].nunique())

# 3. Inspect first image
first_image = df.iloc[0]["image"]["bytes"]
img = Image.open(BytesIO(first_image))

print("\n========== IMAGE INFORMATION ==========")
print("Format:", img.format)
print("Dimensions:", img.size)
print("Mode:", img.mode)

# 4. Save one sample image per category
saved = 0
seen_labels = set()

for _, row in df.iterrows():
    label = str(row["label"])

    if label in seen_labels:
        continue

    image = Image.open(
        BytesIO(row["image"]["bytes"])
    ).convert("RGB")

    safe_label = re.sub(r"[^A-Za-z0-9_-]", "_", label)
    filename = f"sample_{safe_label}.jpg"

    image.save(filename)

    seen_labels.add(label)
    saved += 1

print("\nSample images saved:", saved)
print("Dataset inspection completed!")
