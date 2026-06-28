import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

# 1. Setup our exact settings
vocab_size = 5
d_model = 4
word_labels = ["Test", "Best", "Fuck", "Duck", "Dick"]

# 2. Grab the true, uncompressed 4D weights from our layer
torch.manual_seed(42)
embedding_layer = nn.Embedding(vocab_size, d_model)
raw_weights = embedding_layer.weight.data.numpy()

# 3. Restructure the data into a readable data frame
df = pd.DataFrame(raw_weights, columns=[f"Dim {i+1}" for i in range(d_model)])
df["Word"] = word_labels

# 4. Render the d_model Parallel Coordinates View
plt.figure(figsize=(10, 6))

# Map each word row as its own unique high-dimensional line path
pd.plotting.parallel_coordinates(df, class_column="Word", colormap="Set1", linewidth=3, marker="o", ms=8)

plt.title(f"True d_model ({d_model} Dimensions) Vector Profile Map", fontsize=14, pad=15)
plt.ylabel("Raw Vector Weight Value (Coordinate Position)", fontsize=12)
plt.xlabel("Individual Semantic Dimensions (Features inside d_model)", fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(loc="upper right", fontsize=12)
plt.show()
