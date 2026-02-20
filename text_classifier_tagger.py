from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import hashlib
import re
import sys
import os
import argparse

# --- CLI Argument Parsing ---
parser = argparse.ArgumentParser(description="Non-interactive text classifier/tagger")
parser.add_argument("input_file", help="Path to input text file")
parser.add_argument("--tag", action="store_true", help="Enable tagging")
args = parser.parse_args()

input_file = args.input_file
tag_choice = "yes" if args.tag else "no"
download_choice = "no"

# --- Load model and tokenizer ---
model_path = r"E:\AITAG\model\distilbert_model"
if not os.path.isdir(model_path):
    raise ValueError(f"Directory {model_path} does not exist.")
tokenizer = DistilBertTokenizer.from_pretrained(model_path, local_files_only=True)
model = DistilBertForSequenceClassification.from_pretrained(model_path, num_labels=2, local_files_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# --- Classification function ---
def classify_text(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits.softmax(dim=1)
        label_idx = probs.argmax().item()
        confidence = probs.max().item()
        label = ["Human", "AI"][label_idx] if confidence > 0.7 else "Uncertain"
        return {"label": label, "confidence": confidence}

# --- Tagging function ---
def tag_text(text, result):
    tag_map = {"Human": "H", "AI": "A", "Uncertain": "U"}
    tag = tag_map[result["label"]]
    paragraphs = text.split('\n')
    tagged_paragraphs = []

    for para in paragraphs:
        if para.strip():
            para_result = classify_text(para.strip())
            para_tag = tag_map[para_result["label"]]
            hash_input = para.strip().encode('utf-8') + para_tag.encode('utf-8')
            hash_value = hashlib.sha256(hash_input).hexdigest()[:4]

            def encode_to_whitespace(tag_char, hash_chars):
                binary = ''.join(format(ord(c), '08b') for c in tag_char + hash_chars)
                whitespace = ''.join(chr(0x200B) if bit == '0' else chr(0x00A0) for bit in binary)
                start_seq = chr(0x200B) * 3 + chr(0x00A0) * 2
                end_seq = chr(0x00A0) * 3 + chr(0x200B) * 2
                return start_seq + whitespace + end_seq

            hidden_tag = encode_to_whitespace(para_tag, hash_value)
            tagged_paragraphs.append(para.strip() + hidden_tag)

    reference = hashlib.md5(text.encode('utf-8')).hexdigest()[:8]
    return {
        "label": result["label"],
        "confidence": result["confidence"],
        "tagged_text": '\n'.join(tagged_paragraphs),
        "reference": reference
    }

# --- Decoding function (kept for completeness) ---
def decode_text(tagged_text):
    pattern = r'[\u200B]{3}[\u00A0]{2}([\u200B\u00A0]+)[\u00A0]{3}[\u200B]{2}'
    matches = re.findall(pattern, tagged_text)
    if matches:
        paragraphs = tagged_text.split('\n')
        i = len(matches) - 1
        whitespace_seq = matches[i]
        binary = ''.join('0' if c == chr(0x200B) else '1' for c in whitespace_seq)
        while len(binary) < 40:
            binary += '0'
        binary = binary[:40]
        tag_and_hash = ''.join(chr(int(binary[j:j+8], 2)) for j in range(0, 40, 8))
        if len(tag_and_hash) >= 5:
            tag = tag_and_hash[0]
            label = {"H": "Human", "A": "AI", "U": "Uncertain"}.get(tag, "Unknown")
            return {"original_label": label, "modified": False}
    return {"original_label": "Unknown", "modified": True}

# --- Main Execution ---
with open(input_file, 'r', encoding='utf-8') as f:
    text = f.read()

result = classify_text(text)
print(f"\nClassification Result:\n- Label: {result['label']}\n- Confidence: {result['confidence']:.4f}")

if tag_choice == "yes":
    tagged_result = tag_text(text, result)
    decode_result = decode_text(tagged_result["tagged_text"])
    reference = tagged_result["reference"]
    print(f"\nTagged Text Result:\n- Reference Number: {reference}\n- Text:\n{tagged_result['tagged_text']}")
    print(f"\nDecoded Result: Original Label = {decode_result['original_label']}, Modified = {decode_result['modified']}")
