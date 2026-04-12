import os
import sqlite3
import json
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
import torch.nn.functional as F

IMAGE_FOLDER = r"D:\PBL Project\data\bin_dataset\images"
DB_PATH = r"D:\PBL Project\data\bin_dataset\metadata.sqlite"
EMBEDDING_PATH = r"D:\PBL Project\models\bin_embeddings.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Checking images...")

files = os.listdir(IMAGE_FOLDER)[:15000]
valid_files = []

# 🔥 FILTER VALID IMAGES FIRST
for f in files:
    try:
        path = os.path.join(IMAGE_FOLDER, f)
        img = Image.open(path)
        img.verify()  # check if valid
        valid_files.append(f)
    except:
        continue

print("Valid images found:", len(valid_files))

if len(valid_files) == 0:
    raise ValueError("❌ No valid images at all.")

# ==========================
# LOAD MODEL
# ==========================
print("Loading CLIP...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()

# ==========================
# GENERATE EMBEDDINGS
# ==========================
print("Generating embeddings...")

all_embeddings = []
all_filenames = []

for file in tqdm(valid_files):
    try:
        path = os.path.join(IMAGE_FOLDER, file)
        image = Image.open(path).convert("RGB")

        inputs = processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            features = model.get_image_features(**inputs)

        features = F.normalize(features, dim=-1)

        all_embeddings.append(features.cpu())
        all_filenames.append(file)

    except:
        continue

all_embeddings = torch.cat(all_embeddings)

torch.save({
    "embeddings": all_embeddings,
    "filenames": all_filenames
}, EMBEDDING_PATH)

print("✅ DONE — embeddings saved!")