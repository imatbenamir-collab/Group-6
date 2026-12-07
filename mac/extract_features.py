import io
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# 1. Load the Parquet dataset
print("Loading parquet dataset...")
df = pd.read_parquet("test.parquet")
print(f"Loaded {len(df)} records successfully.")

data = []
skipped = 0

print("\nProcessing images and extracting features...")

for idx, row in df.iterrows():
    label = row["label"]
    image_bytes = row["image"]["bytes"]

    try:
        # Convert bytes to PIL Image, then to OpenCV format (BGR)
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = np.array(pil_img)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 1. Convert to HSV for green masking
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower_green = np.array([25, 30, 30])
        upper_green = np.array([100, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        # 2. Clean mask with morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 3. Find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            skipped += 1
            continue

        # 4. Get the largest contour
        leaf = max(contours, key=cv2.contourArea)

        # 5. Geometric measurements
        area = cv2.contourArea(leaf)
        perimeter = cv2.arcLength(leaf, True)

        rect = cv2.minAreaRect(leaf)
        (_, _), (width, height), _ = rect
        leaf_length = max(width, height)
        leaf_width = min(width, height)

        aspect_ratio = (leaf_length / leaf_width) if leaf_width > 0 else 0
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0

        # 6. Color features inside the leaf mask
        mean_bgr = cv2.mean(image, mask=mask)[:3]
        mean_hsv = cv2.mean(hsv, mask=mask)[:3]

        # 7. Specific class + binary target
        label = str(label)
        disease_status = "Healthy" if "healthy" in label.lower() else "Diseased"
        plant = label.split("_")[0]

        data.append({
            "area": round(area, 2),
            "perimeter": round(perimeter, 2),
            "length": round(leaf_length, 2),
            "width": round(leaf_width, 2),
            "aspect_ratio": round(aspect_ratio, 3),
            "circularity": round(circularity, 4),
            "mean_blue": round(mean_bgr[0], 2),
            "mean_green": round(mean_bgr[1], 2),
            "mean_red": round(mean_bgr[2], 2),
            "mean_hue": round(mean_hsv[0], 2),
            "mean_saturation": round(mean_hsv[1], 2),
            "mean_value": round(mean_hsv[2], 2),
            "plant": plant,
            "disease_name": label,
            "disease_category": disease_status,
        })

    except Exception as e:
        skipped += 1
        continue

# 2. Export
features_df = pd.DataFrame(data)
features_df.to_csv("dataset.csv", index=False)

print(f"\nExtraction complete! 'dataset.csv' has {len(features_df)} rows.")
print(f"Skipped images: {skipped}")
print("\nBinary classes:")
print(features_df["disease_category"].value_counts())
print("\nSpecific classes:")
print(features_df["disease_name"].value_counts())
print(features_df.head())