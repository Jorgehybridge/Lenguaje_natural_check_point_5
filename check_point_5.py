# pip install gensim matplotlib
import numpy as np
import matplotlib.pyplot as plt
import gensim.downloader as api
from sklearn.metrics.pairwise import cosine_similarity  


model = api.load("glove-wiki-gigaword-50")
words = ["man", "woman", "boy", "girl", "king", "queen"]
vecs = np.array([model[w] for w in words])

plt.figure(figsize=(14, 4))
plt.imshow(vecs, cmap="RdBu_r", aspect="auto")
plt.yticks(range(len(words)), words, fontsize=13)
plt.xlabel("Dimensión")
plt.title("Embeddings GloVe (50d)")
plt.colorbar(label="Valor")
plt.tight_layout()
plt.savefig("heatmap.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------

model = api.load("glove-wiki-gigaword-50")

# Vectores de la analogía
king = model["king"]
man = model["man"]
woman = model["woman"]
queen = model["queen"]
result = king - man + woman  # debería ≈ queen

# Apilar para el heatmap
labels = ["king", "− man", "+ woman", "= resultado", "queen (real)"]
vecs = np.array([king, -man, woman, result, queen])

# Heatmap
fig, ax = plt.subplots(figsize=(14, 4))
im = ax.imshow(vecs, cmap="RdBu_r", aspect="auto")
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=13, fontweight="bold")
ax.set_xlabel("Dimensión")
ax.set_title("Analogía: king − man + woman ≈ queen", fontsize=14, fontweight="bold")
plt.colorbar(im, ax=ax, label="Valor")
plt.tight_layout()

# Similitud coseno resultado vs queen
sim = cosine_similarity([result], [queen])[0][0]
ax.annotate(f"similitud coseno(resultado, queen) = {sim:.4f}",
            xy=(0.5, -0.22), xycoords="axes fraction",
            ha="center", fontsize=12, fontstyle="italic")

plt.savefig("analogy_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()