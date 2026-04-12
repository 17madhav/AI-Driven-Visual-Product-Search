import torch
import torch.nn.functional as F
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import os

# ---------------- SETTINGS ----------------
embeddings_path = "models/amazon_embeddings.pt"
paths_path = "models/amazon_image_paths.npy"
query_image_path = "test.jpg"   # Put your test image in root folder

# ---------------- DEVICE ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading CLIP model...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# ---------------- LOAD STORED EMBEDDINGS ----------------
print("Loading stored embeddings...")
stored_embeddings = torch.load(embeddings_path).to(device)
image_paths = np.load(paths_path)

print("Total indexed products:", len(image_paths))

# ---------------- GENERATE QUERY EMBEDDING ----------------
print("Generating query embedding...")

image = Image.open(query_image_path).convert("RGB")

inputs = processor(images=image, return_tensors="pt").to(device)

with torch.no_grad():
    vision_outputs = model.vision_model(pixel_values=inputs["pixel_values"])
    image_features = vision_outputs.pooler_output
    image_features = model.visual_projection(image_features)

image_features = F.normalize(image_features, dim=-1)

# ---------------- COMPUTE SIMILARITY ----------------
print("Computing similarity...")

similarities = torch.matmul(image_features, stored_embeddings.T)
similarities = similarities.squeeze(0)

top_k = 5
top_indices = torch.topk(similarities, top_k).indices

print("\nTop Matching Products:\n")

for idx in top_indices:
    idx = idx.item()
    print(f"{os.path.basename(image_paths[idx])}  |  Score: {similarities[idx].item():.4f}")
