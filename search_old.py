import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

# ---------------- SETTINGS ----------------
paths_path = "models/amazon_image_paths.npy"
query_image_path = "test.jpg"

# ---------------- LOAD ----------------
image_paths = np.load(paths_path)

# 🔥 FAST LIMIT (important)
image_paths = image_paths[:2000]

print("Total images used:", len(image_paths))

# ---------------- FEATURE FUNCTION ----------------
def get_feature(img):
    img = img.resize((64, 64))
    arr = np.array(img).astype(np.float32).flatten()
    return arr / (np.linalg.norm(arr) + 1e-8)

# ---------------- QUERY ----------------
query_img = Image.open(query_image_path).convert("RGB")
query_feat = get_feature(query_img)

# ---------------- SIMILARITY ----------------
features = []
valid_paths = []

for path in image_paths:
    try:
        img = Image.open(path).convert("RGB")
        feat = get_feature(img)
        features.append(feat)
        valid_paths.append(path)
    except:
        continue

features = np.array(features)

similarities = features @ query_feat

top_k = 5
top_indices = np.argsort(similarities)[-top_k:][::-1]

# ---------------- DISPLAY ----------------
plt.figure(figsize=(15,5))

# Query
plt.subplot(1,6,1)
plt.imshow(query_img)
plt.title("Query")
plt.axis("off")

print("\nTop Matches:\n")

for i, idx in enumerate(top_indices):
    path = valid_paths[idx]
    score = similarities[idx]

    print(f"{os.path.basename(path)} | {score:.4f}")

    img = Image.open(path)

    plt.subplot(1,6,i+2)
    plt.imshow(img)
    plt.title(f"{score:.2f}")
    plt.axis("off")

plt.tight_layout()
plt.show()