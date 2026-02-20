from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import hashlib
import re
import sys
import os

# Load the fine-tuned model and tokenizer
model_path = r'E:\AITAG\model\distilbert_model'
if not os.path.isdir(model_path):
    raise ValueError(f"Directory {model_path} does not exist or is not accessible.")
print(f"Loading model and tokenizer from {model_path}")
print(f"Contents: {os.listdir(model_path)}")
tokenizer = DistilBertTokenizer.from_pretrained(model_path, local_files_only=True)
model = DistilBertForSequenceClassification.from_pretrained(model_path, num_labels=2, local_files_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Classification function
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

# Tagging function with paragraph tagging
def tag_text(text, result):
    tag_map = {"Human": "H", "AI": "A", "Uncertain": "U"}
    tag = tag_map[result["label"]]
    paragraphs = text.split('\n')
    tagged_paragraphs = []
    
    for i, para in enumerate(paragraphs):
        if para.strip():
            para_result = classify_text(para.strip())
            para_tag = tag_map[para_result["label"]]
            hash_input = para.strip().encode('utf-8') + para_tag.encode('utf-8')
            hash_value = hashlib.sha256(hash_input).hexdigest()[:4]
            print(f"Debug - Paragraph {i}: Tag = {para_tag}, Hash = {hash_value}")
            
            def encode_to_whitespace(tag_char, hash_chars):
                binary = ''.join(format(ord(c), '08b') for c in tag_char + hash_chars)
                whitespace = ''.join(chr(0x200B) if bit == '0' else chr(0x00A0) for bit in binary)
                start_seq = chr(0x200B) * 3 + chr(0x00A0) * 2
                end_seq = chr(0x00A0) * 3 + chr(0x200B) * 2
                return start_seq + whitespace + end_seq
            
            hidden_tag = encode_to_whitespace(para_tag, hash_value)
            tagged_paragraphs.append(para.strip() + hidden_tag)
            print(f"Debug - Tagged Paragraph {i}: '{para.strip() + hidden_tag}'")
    
    reference = hashlib.md5(text.encode('utf-8')).hexdigest()[:8]  # Simple reference number
    return {"label": result["label"], "confidence": result["confidence"], "tagged_text": '\n'.join(tagged_paragraphs), "reference": reference}

# Decoding function with comprehensive integrity check
def decode_text(tagged_text):
    print(f"Debug - Decoding text: {tagged_text}")
    if not '\n' in tagged_text:
        return {"original_label": "N/A", "modified": False}
    
    pattern = r'[\u200B]{3}[\u00A0]{2}([\u200B\u00A0]+)[\u00A0]{3}[\u200B]{2}'
    matches = re.findall(pattern, tagged_text)
    print(f"Debug - Matches found: {matches}")
    if matches:
        paragraphs = tagged_text.split('\n')
        for i, whitespace_seq in enumerate(matches):
            if i < len(paragraphs):
                binary = ''.join('0' if c == chr(0x200B) else '1' for c in whitespace_seq)
                while len(binary) < 40:
                    binary += '0'
                binary = binary[:40]
                tag_and_hash = ''
                for j in range(0, 40, 8):
                    byte = binary[j:j+8]
                    if byte:
                        tag_and_hash += chr(int(byte, 2))
                print(f"Debug - Tag and Hash (raw): {tag_and_hash}")
                if len(tag_and_hash) >= 5:
                    tag = tag_and_hash[0]
                    encoded_hash = tag_and_hash[1:5]
                    label = {"H": "Human", "A": "AI", "U": "Uncertain"}.get(tag, "Unknown")
                    part_with_tag = paragraphs[i]
                    original_text = re.sub(pattern, '', part_with_tag, count=1).strip()
                    print(f"Debug - Paragraph {i}: Original Text = '{original_text}'")
                    print(f"Debug - Encoded Hash = '{encoded_hash}', Current Hash = '{hashlib.sha256((original_text.encode('utf-8') + tag.encode('utf-8'))).hexdigest()[:4]}'")
                    modified = hashlib.sha256((original_text.encode('utf-8') + tag.encode('utf-8'))).hexdigest()[:4] != encoded_hash
                    if modified:
                        return {"original_label": label, "modified": modified}
        i = len(matches) - 1
        whitespace_seq = matches[i]
        binary = ''.join('0' if c == chr(0x200B) else '1' for c in whitespace_seq)
        while len(binary) < 40:
            binary += '0'
        binary = binary[:40]
        tag_and_hash = ''
        for j in range(0, 40, 8):
            byte = binary[j:j+8]
            if byte:
                tag_and_hash += chr(int(byte, 2))
        if len(tag_and_hash) >= 5:
            tag = tag_and_hash[0]
            encoded_hash = tag_and_hash[1:5]
            label = {"H": "Human", "A": "AI", "U": "Uncertain"}.get(tag, "Unknown")
            part_with_tag = paragraphs[i]
            original_text = re.sub(pattern, '', part_with_tag, count=1).strip()
            return {"original_label": label, "modified": False}
    return {"original_label": "Unknown", "modified": True}

# Main execution with file input for PC
if len(sys.argv) != 2:
    print("Usage: python text_classifier_tagger.py <input_file>")
    sys.exit(1)

input_file = sys.argv[1]
with open(input_file, 'r', encoding='utf-8') as file:
    text = file.read()

result = classify_text(text)
print(f"\nClassification Result:\n- Label: {result['label']}\n- Confidence: {result['confidence']:.4f}")

# Prompt for tagging
tag_choice = input("\nTag this text? (yes/no): ").lower().strip()
if tag_choice == 'yes':
    tagged_result = tag_text(text, result)
    decode_result = decode_text(tagged_result["tagged_text"])
    reference = tagged_result["reference"]
    print(f"\nTagged Text Result:\n- Reference Number: {reference}\n- Text:\n{tagged_result['tagged_text']}")
    print(f"\nDecoded Result: Original Label = {decode_result['original_label']}, Modified = {decode_result['modified']}")
    
    # Option to download tagged text
    download_choice = input("\nDownload tagged text as .txt? (yes/no): ").lower().strip()
    if download_choice == 'yes':
        output_file = f"tagged_text_{reference}.txt"
        with open(output_file, 'w', encoding='utf-8') as file:
            file.write(tagged_result["tagged_text"])
        print(f"\nTagged text saved as {output_file}")
else:
    print("\nTagging skipped.")

# Optional modification via command-line arguments
if len(sys.argv) > 2:
    modify_word = sys.argv[2]
    new_word = sys.argv[3]
    modified_text = (tagged_result["tagged_text"] if tag_choice == 'yes' else text).replace(modify_word, new_word)
    print(f"\nModified Paragraph (Raw): {modified_text}")
    decode_result = decode_text(modified_text)
    print(f"\nModified Paragraph:\n{modified_text}")
    print(f"\nDecoded Result (Modified): Original Label = {decode_result['original_label']}, Modified = {decode_result['modified']}")