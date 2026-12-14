"""
Makes a side-by-side picture: your image + baseline answer + RAG answer.
Run this AFTER blip2_rag.py has produced a `result` dict for your image.
Save this as make_figure.py in the same folder, then run:
    python make_figure.py
"""

import matplotlib.pyplot as plt
from PIL import Image
from blip2_rag import answer_with_rag  # reuses everything from step 3

# ---- CHANGE THESE ----
image_path = "dog.jpg"
question = "Tell me something about this animal."
# -----------------------

result = answer_with_rag(image_path, question)
image = Image.open(image_path).convert("RGB")

fig, ax = plt.subplots(1, 1, figsize=(7, 8))
ax.imshow(image)
ax.axis("off")

caption_text = (
    f"Question: {question}\n\n"
    f"Baseline (no RAG):\n{result['baseline_answer']}\n\n"
    f"With RAG (retrieved facts used):\n{result['rag_answer']}"
)
plt.figtext(0.5, -0.02, caption_text, wrap=True, ha="center", fontsize=10)

plt.tight_layout()
plt.savefig("blip2_rag_comparison.png", dpi=200, bbox_inches="tight")
print("Saved figure as blip2_rag_comparison.png")
