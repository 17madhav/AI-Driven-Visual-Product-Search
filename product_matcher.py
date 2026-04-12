import torch
import pandas as pd
import os
from transformers import CLIPProcessor, CLIPModel
import torch.nn.functional as F

print("Loading CLIP model...")

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

model.eval()

print("CLIP model loaded successfully!")

# Load cleaned product CSV
csv_path = os.path.join("data", "processed", "clean_products.csv")
df = pd.read_csv(csv_path)

print("Total products:", len(df))

# Reduce for speed
df = df.head(2000)

product_names = df["productDisplayName"].tolist()

print("Generating product embeddings...")

# Tokenize text
inputs = processor(
    text=product_names,
    return_tensors="pt",
    padding=True,
    truncation=True
)

with torch.no_grad():
    # Forward pass through TEXT model only
    text_outputs = model.text_model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"]
    )

    pooled_output = text_outputs.pooler_output

    # Apply projection layer manually (CLIP requirement)
    text_features = model.text_projection(pooled_output)

# Normalize embeddings
text_features = F.normalize(text_features, dim=-1)

# Save embeddings
os.makedirs("models", exist_ok=True)

torch.save(text_features, "models/product_embeddings.pt")
df.to_csv("models/product_metadata.csv", index=False)

print("Embeddings saved correctly as pure tensor!")
