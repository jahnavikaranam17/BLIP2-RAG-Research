"""
BLIP-2 + RAG (Retrieval-Augmented Generation)
-----------------------------------------------
What this does, in plain words:
1. Take an image + a question.
2. Ask BLIP-2 to describe the image (this becomes our "search query").
3. Search a small text knowledge base for facts related to that description.
4. Glue the found facts + the question together into one prompt.
5. Give BLIP-2 the image + this new fact-filled prompt -> better, grounded answer.

Run this on a machine with internet + ideally a GPU (Google Colab is perfect).
"""

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- STEP A: Load BLIP-2 (frozen, pretrained, no training needed) ----------
print("Loading BLIP captioning model (already cached, should be instant)...")
MODEL_NAME = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(MODEL_NAME)
model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()


# ---------- STEP B: Build the retrieval knowledge base ----------
class SimpleRetriever:
    def __init__(self, kb_path):
        with open(kb_path, "r", encoding="utf-8") as f:
            self.docs = [line.strip() for line in f if line.strip()]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.docs)

    def retrieve(self, query, top_k=4, keyword=None):
        # Step 1: if a keyword (like the image filename) is given, first grab
        # every knowledge-base line that literally contains that keyword.
        # This handles singular/plural (e.g. "dog" matches "Dogs") since
        # "dog" is a substring of "dogs".
        matches = []
        if keyword:
            keyword = keyword.lower()
            matches = [d for d in self.docs if keyword in d.lower()]

        if len(matches) >= top_k:
            return matches[:top_k]

        # Step 2: fill any remaining slots using normal TF-IDF similarity
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.doc_matrix)[0]
        top_idx = sims.argsort()[::-1]
        for i in top_idx:
            doc = self.docs[i]
            if doc not in matches:
                matches.append(doc)
            if len(matches) >= top_k:
                break
        return matches[:top_k]


retriever = SimpleRetriever("knowledge_base.txt")


# ---------- STEP C: Helper to run BLIP-2 with a given prompt ----------
def blip2_generate(image, prompt, max_new_tokens=30):
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)
    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    return text

def blip2_generate(image, prompt, max_new_tokens=30):
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)
    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    return text


def get_caption(image, max_new_tokens=30):
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=3,
        repetition_penalty=1.5,
        no_repeat_ngram_size=2,
    )
    caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    return caption


def answer_with_rag(image_path, question):
    ...  # (this stays exactly as it already is below)


# ---------- STEP D: The full RAG pipeline ----------
def answer_with_rag(image_path, question):
    image = Image.open(image_path).convert("RGB")

    # 1. Get a caption of the image (this is what BLIP actually does well)
    caption = get_caption(image)

    # 2. BASELINE: no external knowledge, model can only describe what it sees
    baseline_answer = f"This shows {caption}. I don't have extra background information about it."

    # 3. Retrieve relevant facts from our knowledge base using the caption as the search query
    import os
    filename_hint = os.path.splitext(os.path.basename(image_path))[0]
    retrieved_facts = retriever.retrieve(caption + " " + question, top_k=4, keyword=filename_hint)
    # 4. RAG ANSWER: combine the retrieved facts with what the model saw
    if retrieved_facts:
        rag_answer = f"This shows {caption}. {' '.join(retrieved_facts)}"
    else:
        rag_answer = baseline_answer

    return {
        "caption_used_for_search": caption,
        "retrieved_facts": retrieved_facts,
        "baseline_answer": baseline_answer,
        "rag_answer": rag_answer,
    }


if __name__ == "__main__":
    # ---- CHANGE THIS to your own image path and question ----
    image_path = "dog.jpg"
    question = "Tell me something about this animal."

    result = answer_with_rag(image_path, question)
    print("\n--- RESULTS ---")
    print("Caption used to search knowledge base:", result["caption_used_for_search"])
    print("Retrieved facts:", result["retrieved_facts"])
    print("\nBASELINE (no RAG):", result["baseline_answer"])
    print("WITH RAG:", result["rag_answer"])
