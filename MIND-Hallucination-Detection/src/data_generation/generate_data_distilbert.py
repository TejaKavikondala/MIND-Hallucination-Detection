"""
Stage 1: Pseudo-Label Data Generation (DistilBERT)

Adapts the MIND data generation pipeline for DistilBERT, using masked language
modeling to generate entity replacements instead of causal LM token prediction.

Usage:
    python -m src.data_generation.generate_data_distilbert \
        --wiki_path data/wiki --output_path data/output/distilbert
"""

import os
import argparse
import json
import torch
import spacy
from tqdm import tqdm
from transformers import DistilBertTokenizer, DistilBertForMaskedLM


def delete_substrings(lst):
    """Remove strings that are substrings of other strings in the list."""
    substrings = []
    lst = list(set(lst))
    for s in lst:
        if any(s in o for o in lst if o != s):
            substrings.append(s)
    for s in substrings:
        lst.remove(s)
    return lst


def find_boundaries(text, words):
    """Find word-level boundaries for entity spans in text."""
    boundaries = []
    for word in words:
        ntext = text
        while True:
            start = ntext.find(word)
            if start == -1:
                break
            end = start + len(word) - 1
            while start > 0 and ntext[start - 1] != " ":
                start -= 1
            while end < len(ntext) - 1 and ntext[end + 1] != " ":
                end += 1
            boundaries.append("".join([ntext[i] for i in range(start, end + 1)]))
            ntext = ntext[end + 1:]
    return boundaries


def get_entities(text, nlp):
    """Extract named entities with their positions using spaCy."""
    entities_ = list(set([str(e) for e in nlp(text).ents]))
    entities_ = find_boundaries(text, entities_)
    entities = delete_substrings(entities_)
    all_entities = []
    for i in range(len(text)):
        for e in entities:
            if text[i:].startswith(e):
                all_entities.append((e, i))
    return all_entities


def replace_entity_with_mask(text, entity, idx):
    """Replace an entity in text with [MASK] token for MLM prediction."""
    return text[:idx] + "[MASK]" + text[idx + len(entity):]


def main(args):
    """Main DistilBERT data generation pipeline."""
    print("Loading DistilBERT model...")
    tokenizer = DistilBertTokenizer.from_pretrained(args.model_name)
    model = DistilBertForMaskedLM.from_pretrained(args.model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    os.makedirs(args.output_path, exist_ok=True)
    nlp = spacy.load('en_core_web_sm')

    for data_type in ["train", "valid", "test"]:
        wiki_file = os.path.join(args.wiki_path, f"wiki_{data_type}.json")
        if not os.path.exists(wiki_file):
            print(f"Warning: {wiki_file} not found, skipping {data_type}")
            continue

        result = []
        with open(wiki_file, encoding='utf-8') as f:
            data = json.load(f)

        print(f"\nProcessing {data_type} split ({len(data)} articles)...")
        for ii, d in tqdm(enumerate(data), total=len(data)):
            text = " ".join(d["sentences"][:2])
            entities_ = get_entities(text, nlp)

            # Deduplicate by position
            entities = []
            idx_ = []
            for e in entities_:
                if e[1] not in idx_:
                    idx_.append(e[1])
                    entities.append(e)

            mytexts = []
            new_entities = []
            original_entities = []
            ret = {"original_text": text, "title": d["title"]}

            for e, idx in entities:
                if idx == 0 or e in d["title"]:
                    continue

                # Create masked version and predict replacements
                masked_text = replace_entity_with_mask(text, e, idx)
                inputs = tokenizer(masked_text, return_tensors="pt", truncation=True, max_length=512)
                inputs = {k: v.to(device) for k, v in inputs.items()}

                # Find mask position
                mask_token_id = tokenizer.mask_token_id
                mask_positions = (inputs["input_ids"] == mask_token_id).nonzero(as_tuple=True)

                if len(mask_positions[1]) == 0:
                    continue

                mask_idx = mask_positions[1][0]

                with torch.no_grad():
                    outputs = model(**inputs)

                # Get top-k predictions for masked position
                logits = outputs.logits[0, mask_idx]
                top_k = torch.topk(logits, k=args.topk)
                top_tokens = top_k.indices.tolist()

                # Check if original entity token is in top predictions
                original_tokens = tokenizer.encode(e, add_special_tokens=False)
                if len(original_tokens) > 0 and original_tokens[0] in top_tokens:
                    continue

                # Generate replacement text for each top prediction
                for token_id in top_tokens:
                    replacement = tokenizer.decode([token_id]).strip()

                    # Filter: skip if replacement overlaps with original
                    if replacement.lower() in text.lower() or e.lower() in replacement.lower():
                        continue
                    if len(replacement) < 2:
                        continue

                    # Construct hallucinated text
                    hallu_text = text[:idx] + "@@" + replacement + "@@" + text[idx + len(e):]
                    mytexts.append(hallu_text)
                    new_entities.append(replacement.lower())
                    original_entities.append((e, idx))
                    break  # Take only the best non-overlapping replacement

            ret["texts"] = mytexts
            ret["new_entities"] = new_entities
            ret["original_entities"] = original_entities
            result.append(ret)

        # Save results
        output_file = os.path.join(args.output_path, f"data_{data_type}.json")
        with open(output_file, "w+", encoding='utf-8') as f:
            json.dump(result, f, indent=4)
        print(f"Saved {len(result)} samples to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate pseudo-labeled hallucination data (DistilBERT)")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--wiki_path", type=str, default="data/wiki")
    parser.add_argument("--output_path", type=str, default="data/output/distilbert")
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args)
