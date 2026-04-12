import torch
import os
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm
import numpy as np

# ---------------- SETTINGS ----------------
image_folder = "data/raw/amazon"   # change if needed
batch_size = 32
embeddings_save_path = "models/amazon_embeddings.pt"
paths_save_path = "models/amazon_image_paths.npy"

# ---------------- DEVICE ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading CLIP...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# ---------------- LOAD IMAGE FILES ----------------
image_files = os.listdir(image_folder)

all_embeddings = []
all_paths = []

print("Processing full Amazon dataset...")

for i in tqdm(range(0, len(image_files), batch_size)):

    batch_files = image_files[i:i + batch_size]
    images = []
    valid_paths = []

    for file in batch_files:
        path = os.path.join(image_folder, file)

        try:
            img = Image.open(path).convert("RGB")
            images.append(img)
            valid_paths.append(path)
        except:
            continue

    if len(images) == 0:
        continue

    inputs = processor(images=images, return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        vision_outputs = model.vision_model(pixel_values=inputs["pixel_values"])
        image_features = vision_outputs.pooler_output
        image_features = model.visual_projection(image_features)

    image_features = torch.nn.functional.normalize(image_features, dim=-1)

    all_embeddings.append(image_features.cpu())
    all_paths.extend(valid_paths)

# ---------------- SAVE RESULTS ----------------
all_embeddings = torch.cat(all_embeddings)

os.makedirs("models", exist_ok=True)

torch.save(all_embeddings, embeddings_save_path)
np.save(paths_save_path, np.array(all_paths))

print("\nDone.")
print("Total images processed:", len(all_paths))
