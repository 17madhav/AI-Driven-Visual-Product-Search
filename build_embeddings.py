import torch
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import os
from tqdm import tqdm

# -------- SETTINGS --------
image_folder = "data/raw/amazon"
save_embeddings = "models/amazon_embeddings.pt"
save_paths = "models/amazon_image_paths.npy"

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------- LOAD MODEL --------
print("Loading CLIP...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# -------- LOAD FILES --------
files = os.listdir(image_folder)   # safe limit

print("Total images:", len(files))

embeddings = []
image_paths = []

# -------- LOOP --------
for file in tqdm(files, desc="Processing"):
    path = os.path.join(image_folder, file)

    try:
        image = Image.open(path).convert("RGB")

        inputs = processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)

        with torch.no_grad():
          outputs = model.vision_model(pixel_values=pixel_values)
          features = outputs.pooler_output
          features = model.visual_projection(features)

        # normalize
        features = features / features.norm(dim=-1, keepdim=True)

        embeddings.append(features.cpu())
        image_paths.append(path)

    except Exception as e:
        # skip broken images silently
        continue

# -------- SAFETY --------
if len(embeddings) == 0:
    raise ValueError("❌ 0 embeddings बने — path ya model issue hai")

# -------- SAVE --------
embeddings = torch.cat(embeddings)

torch.save(embeddings, save_embeddings)
np.save(save_paths, image_paths)

print("\n✅ DONE")
print("Saved embeddings:", len(image_paths))