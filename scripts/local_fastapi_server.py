# local_fastapi_server.py
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import torch
import hashlib
import re
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

app = FastAPI(title="Local AI Classifier/Tagger API", version="0.2.0")

# Allow frontend on localhost
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://127.0.0.1", "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Request/Response Models ---

class TextRequest(BaseModel):
    text: str

class ResponsePayload(BaseModel):
    label: str
    confidence: float
    confidence_str: str
    phrase: str
    reference: str | None = None
    taggedText: str | None = None
    decoded: dict | None = None
    raw: str | None = None

# --- Load Model ---
MODEL_PATH = r"E:\AITAG\model\distilbert_model"
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH, num_labels=2, local_files_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

LABEL_MAP = ["Human", "AI"]

# --- Helper functions ---

def classify_text(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits.softmax(dim=1)
        idx = probs.argmax().item()
        confidence = probs.max().item()
        label = LABEL_MAP[idx] if confidence > 0.7 else "Uncertain"
        return {"label": label, "confidence": confidence, "probs": probs.tolist()}

def get_phrase(label: str, confidence: float) -> str:
    if label == "AI":
        if confidence > 0.95:
            return "Highly likely AI-generated"
        elif confidence > 0.8:
            return "Likely AI-generated"
        else:
            return "Possibly AI-generated"
    elif label == "Human":
        if confidence > 0.95:
            return "Highly likely human-written"
        elif confidence > 0.8:
            return "Likely human-written"
        else:
            return "Possibly human-written"
    else:
        return "Uncertain classification"

def tag_text(text: str, result: dict):
    tag_map = {"Human": "H", "AI": "A", "Uncertain": "U"}
    tag = tag_map[result["label"]]
    paragraphs = text.split("\n")
    tagged_paragraphs = []

    for para in paragraphs:
        if not para.strip():
            continue
        para_result = classify_text(para.strip())
        para_tag = tag_map[para_result["label"]]
        hash_value = hashlib.sha256(para.strip().encode() + para_tag.encode()).hexdigest()[:4]

        def encode_to_whitespace(tag_char, hash_chars):
            binary = "".join(format(ord(c), "08b") for c in tag_char + hash_chars)
            whitespace = "".join(chr(0x200B) if b == "0" else chr(0x00A0) for b in binary)
            start_seq = chr(0x200B) * 3 + chr(0x00A0) * 2
            end_seq = chr(0x00A0) * 3 + chr(0x200B) * 2
            return start_seq + whitespace + end_seq

        tagged_paragraphs.append(para.strip() + encode_to_whitespace(para_tag, hash_value))

    reference = hashlib.md5(text.encode()).hexdigest()[:8]
    return {"label": result["label"], "confidence": result["confidence"], "tagged_text": "\n".join(tagged_paragraphs), "reference": reference}

def decode_text(tagged_text: str, fallback_label="Unknown") -> dict:
    pattern = r"[\u200B]{3}[\u00A0]{2}([\u200B\u00A0]+)[\u00A0]{3}[\u200B]{2}"
    matches = re.findall(pattern, tagged_text)
    if not matches:
        return {"originalLabel": fallback_label, "modified": False}

    paragraphs = tagged_text.split("\n")
    whitespace_seq = matches[0]
    binary = "".join("0" if c == chr(0x200B) else "1" for c in whitespace_seq)
    binary = (binary + "0" * 40)[:40]
    tag_and_hash = "".join(chr(int(binary[i:i+8], 2)) for i in range(0, 40, 8) if binary[i:i+8])
    tag_char = tag_and_hash[0] if tag_and_hash else "U"
    label = {"H": "Human", "A": "AI", "U": "Uncertain"}.get(tag_char, fallback_label)

    # Check modification
    part = paragraphs[0]
    original_text = re.sub(pattern, "", part, count=1).strip()
    encoded_hash = tag_and_hash[1:5] if len(tag_and_hash) >= 5 else ""
    current_hash = hashlib.sha256(original_text.encode() + tag_char.encode()).hexdigest()[:4]
    modified = encoded_hash != current_hash

    return {"originalLabel": label, "modified": modified}

# --- API Endpoints ---

@app.post("/classify", response_model=ResponsePayload)
def classify(req: TextRequest):
    result = classify_text(req.text)
    reference = hashlib.md5(req.text.encode()).hexdigest()[:8]
    phrase = get_phrase(result["label"], result["confidence"])
    confidence_str = f"{result['confidence']*100:.2f}%"
    return ResponsePayload(
        label=result["label"],
        confidence=result["confidence"],
        confidence_str=confidence_str,
        phrase=phrase,
        reference=reference,
        raw=str(result)
    )

@app.post("/tag", response_model=ResponsePayload)
def tag(req: TextRequest):
    result = classify_text(req.text)
    tagged = tag_text(req.text, result)
    decoded = decode_text(tagged["tagged_text"], fallback_label=result["label"])
    confidence_str = f"{result['confidence']*100:.2f}%"
    phrase = get_phrase(result["label"], result["confidence"])
    return ResponsePayload(
        label=result["label"],
        confidence=result["confidence"],
        confidence_str=confidence_str,
        phrase=phrase,
        reference=tagged["reference"],
        taggedText=tagged["tagged_text"],
        decoded=decoded,
        raw=str(result)
    )

@app.post("/decode", response_model=ResponsePayload)
def decode(req: TextRequest):
    decoded = decode_text(req.text)
    return ResponsePayload(
        label=decoded["originalLabel"],
        confidence=0,
        confidence_str="0%",
        phrase="Decoded text",
        reference=None,
        taggedText=req.text,
        decoded=decoded,
        raw=None
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
