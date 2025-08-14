import os
import json
import requests
import base64

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llava"

def ask_ollama_vlm(image_paths, question):
    images_b64 = []
    for image_path in image_paths:
        with open(image_path, "rb") as img_file:
            image_bytes = img_file.read()
        images_b64.append(base64.b64encode(image_bytes).decode("utf-8"))
    payload = {
        "model": MODEL_NAME,
        "prompt": question,
        "images": images_b64,
        "stream": False
    }
    response = requests.post(OLLAMA_URL, json=payload)
    response.raise_for_status()
    return response.json()["response"].strip()

with open("dataset_level4.json") as f:
    dataset = json.load(f)

print("\n--- Running Level 4 Experiments (Ollama VLM) ---\n")
for item in dataset:
    image_paths = item["paths"]
    answer = ask_ollama_vlm(image_paths, item["question"])
    print(f"Question: {item['question']}")
    print(f"Model Answer: {answer}\n")