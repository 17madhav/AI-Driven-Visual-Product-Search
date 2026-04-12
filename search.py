import torch
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import matplotlib.pyplot as plt
import os

# -------- SETTINGS --------
embeddings_path = "models/amazon_embeddings.pt"
paths_path = "models/amazon_image_paths.npy"
query_image_path = "test.jpg"

top_k = 7   

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------- LOAD MODEL --------
print("Loading CLIP...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# -------- LOAD DATA --------
print("Loading embeddings...")
embeddings = torch.load(embeddings_path).to(device)
image_paths = np.load(paths_path)

print("Total images:", len(image_paths))

# -------- QUERY --------
print("Processing query...")
image = Image.open(query_image_path).convert("RGB")

inputs = processor(images=image, return_tensors="pt")
pixel_values = inputs["pixel_values"].to(device)

with torch.no_grad():
    vision_outputs = model.vision_model(pixel_values=pixel_values)
    query_feat = vision_outputs.pooler_output
    query_feat = model.visual_projection(query_feat)

query_feat = query_feat / query_feat.norm(dim=-1, keepdim=True)

# -------- SIMILARITY --------
print("Finding matches...")
similarities = torch.matmul(query_feat, embeddings.T).squeeze(0)

top_indices = torch.topk(similarities, top_k).indices

# -------- DISPLAY --------
plt.figure(figsize=(20,5))

# Query image
plt.subplot(1, top_k + 1, 1)
plt.imshow(image)
plt.title("Query")
plt.axis("off")

print("\nTop Matches:\n")

for i, idx in enumerate(top_indices):
    idx = idx.item()
    path = image_paths[idx]
    score = similarities[idx].item()

    print(f"{os.path.basename(path)} | Score: {score:.4f}")

    try:
        img = Image.open(path)
        plt.subplot(1, top_k + 1, i + 2)
        plt.imshow(img)
        plt.title(f"{score:.2f}")
        plt.axis("off")
    except:
        continue

# plt.show(block=False)   

# -------- ACCURACY --------
threshold = 0.75

match_count = 0
  
for idx in top_indices:
    score = similarities[idx].item()
    if score >= threshold:
        match_count += 1

accuracy = (match_count / top_k) * 100

print(f"\nTop-{top_k} Accuracy: {accuracy:.2f}%")

# -------- SHOW --------
plt.show()