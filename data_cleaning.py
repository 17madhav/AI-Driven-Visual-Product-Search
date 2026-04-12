import pandas as pd
import os
import cv2

print("SCRIPT STARTED")

# Correct relative paths
csv_path = os.path.join("data", "raw", "products", "styles.csv")
image_input_folder = os.path.join("data", "raw", "products", "images")
image_output_folder = os.path.join("data", "processed", "product_images")

# Debug checks
print("CSV Path:", csv_path)
print("CSV Exists?", os.path.exists(csv_path))
print("Images Folder Exists?", os.path.exists(image_input_folder))

# Create processed folders
os.makedirs(os.path.join("data", "processed"), exist_ok=True)
os.makedirs(image_output_folder, exist_ok=True)

# Load dataset
df = pd.read_csv(csv_path, on_bad_lines="skip")

print("Original Dataset Shape:", df.shape)

# Remove missing values
df = df.dropna()

print("After Removing Missing Values:", df.shape)

# Keep only important columns
df = df[["id", "productDisplayName"]]

# Save cleaned CSV
clean_csv_path = os.path.join("data", "processed", "clean_products.csv")
df.to_csv(clean_csv_path, index=False)

print("Cleaned CSV saved at:", clean_csv_path)

# Resize images to 224x224
for file in os.listdir(image_input_folder):
    try:
        img_path = os.path.join(image_input_folder, file)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (224, 224))
        cv2.imwrite(os.path.join(image_output_folder, file), img)

    except Exception as e:
        print("Error processing:", file)
        continue

print("Image resizing completed.")
