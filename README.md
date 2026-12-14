# Multimodal Image Understanding with Retrieval-Augmented Knowledge Grounding

**A BLIP + TF-IDF Retrieval Prototype**

## 1. Project Overview

This project explores retrieval-augmented knowledge grounding for image-based question answering using a pretrained BLIP image-captioning model and a TF-IDF-based retrieval mechanism.

The system generates image captions, retrieves relevant information from an external text knowledge base using cosine similarity, and combines the visual description with retrieved facts.

## 2. Objectives

- Generate captions from input images.
- Retrieve relevant facts from an external knowledge base.
- Combine visual descriptions with retrieved information.
- Compare baseline descriptions with knowledge-enriched responses.
- Investigate retrieval relevance and factual grounding challenges.

## 3. System Architecture

1. Input an image and a question.
2. Generate an image caption using BLIP.
3. Use the caption and question to form a retrieval query.
4. Retrieve relevant knowledge using TF-IDF and cosine similarity.
5. Combine the caption with retrieved facts.
6. Compare the baseline and retrieval-enriched outputs.

## 4. Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Salesforce BLIP Image Captioning Base
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- PIL (Pillow)

## 5. Project Structure

- `blip2_rag.py` – Main Python implementation.
- `knowledge_base.txt` – External text knowledge base.
- `make_figure.py` – Figure generation script.
- `blip2_rag_comparison.png` – Baseline and retrieval-enriched output comparison.
- `dog.jpg` – Sample input image.
- `taj.jpg` – Sample input image.
- `Research Paper.pdf` – Research documentation.

## 6. Current Implementation

The current prototype uses BLIP image captioning rather than BLIP-2. It implements TF-IDF-based document retrieval and cosine similarity to identify relevant knowledge-base entries.

The retrieved facts are appended to the generated image caption to produce a knowledge-enriched response. This implementation does not use an additional LLM to generate a new answer from the retrieved facts.

## 7. Research Limitations

- Retrieval quality depends on the content of the knowledge base.
- TF-IDF relies on lexical similarity and may miss semantic relationships.
- Retrieved facts may not always be relevant to the image.
- Appending retrieved facts does not guarantee factual consistency.
- The current prototype does not implement independent answer verification.
- The current model is BLIP, not BLIP-2.

## 8. Future Research Directions

- Explore BLIP-2-based visual understanding.
- Investigate semantic retrieval techniques.
- Improve retrieval relevance and knowledge integration.
- Explore LLM-based response generation.
- Evaluate factual accuracy and response reliability.

## 9. Research Status

This repository presents an experimental prototype for image captioning and retrieval-based knowledge enrichment. Future directions are research goals and should not be interpreted as completed implementations.