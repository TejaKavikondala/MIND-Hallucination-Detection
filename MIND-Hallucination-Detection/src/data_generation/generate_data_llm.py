"""
Stage 1: Pseudo-Label Data Generation (LLM-based)

Generates hallucinated training pairs from Wikipedia sentences by:
1. Extracting named entities using spaCy NER
2. Forcing the LLM to predict alternative entities via top-k decoding
3. Creating (original, hallucinated) sentence pairs

Usage:
    python -m src.data_generation.generate_data_llm \
        --model_family llamabase --model_type 7b \
        --wiki_path data/wiki --output_path data/output/llamabase7b
"""

import os
import argparse
import json
import torch
import spacy
from tqdm import tqdm

from src.utils.model_loader import get_model
from src.utils.chat_templates import chat_change_with_answer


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


def find_first_and_next_token(text, e, idx, input_id, tokenizer, at_id, model_family, prompt=""):
    """Find the first replacement token and next original token for entity perturbation."""
    new_text = f"{text[:idx].strip()} {text[idx:].replace(e, e + ' @', 1).strip()}"
    new_input_id = tokenizer(prompt + new_text.strip(), return_tensors='pt')['input_ids'].tolist()[0]

    for i in range(len(input_id[0])):
        if input_id[0][i] != new_input_id[i]:
            return []

    if model_family == "falcon":
        correct_id = tokenizer(text.strip(), return_tensors='pt')['input_ids'].tolist()[0]
        ap = 0
        for i in range(len(new_input_id)):
            if i >= len(correct_id):
                return []
            if correct_id[i] != new_input_id[i]:
                next_token = correct_id[i]
                ap = i
                break
        first_token = new_input_id[len(input_id[0])]
        try:
            return [first_token, next_token, ap - 1 - len(input_id[0]), correct_id[ap:]]
        except Exception:
            return []

    first_token = new_input_id[len(input_id[0])]

    if isinstance(at_id, list):
        at_position = len(new_input_id) - 1
        for i in range(len(new_input_id)):
            if new_input_id[i] < first_token:
                continue
            if new_input_id[i] in at_id:
                at_position = i
                break
    else:
        if at_id not in new_input_id:
            return []
        at_position = new_input_id.index(at_id)

    if at_position == len(new_input_id) - 1:
        return []

    next_token = new_input_id[at_position + 1]
    return [first_token, next_token, at_position - len(input_id[0]), new_input_id[at_position + 1:]]


def main(args):
    """Main data generation pipeline."""
    print(f"Loading model: {args.model_family}{args.model_type}")
    model, tokenizer, generation_config, at_id = get_model(args.model_type, args.model_family, 1)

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
            original_entity = []
            ret = {"original_text": text, "title": d["title"]}

            prompt_chat = [{"role": "user", "content": f"Question: Tell me something about {d['title']}.\nAnswer: "}]

            for e, idx in entities:
                if idx == 0 or e in d["title"]:
                    continue

                # Tokenize prefix
                if "chat" not in args.model_family:
                    if args.model_family == "vicuna":
                        p_ = (
                            f"A chat between a curious user and an artificial intelligence assistant. "
                            f"The assistant gives helpful, detailed, and polite answers to the user's questions.\n\n"
                            f"USER: Question: Tell me something about {d['title']}.\nAnswer: \nASSISTANT: "
                        )
                        input_id = tokenizer(p_ + text[:idx].strip(), return_tensors='pt')['input_ids'].tolist()
                    else:
                        input_id = tokenizer(text[:idx].strip(), return_tensors='pt')['input_ids'].tolist()
                        p_ = ""
                    tokens = find_first_and_next_token(text, e, idx, input_id, tokenizer, at_id, args.model_family, p_)
                else:
                    input_id = chat_change_with_answer(prompt_chat, text[:idx].strip(), tokenizer)
                    tokens = find_first_and_next_token(text, e, idx, input_id, tokenizer, at_id, args.model_family)

                if not tokens:
                    continue

                first_, next_, entity_len, last_id = tokens

                # Generate alternative entity
                output = model.generate(torch.tensor(input_id).to(model.device), **generation_config)
                values, indices = torch.topk(output.scores[0], k=args.topk)

                if first_ in indices[0].tolist():
                    continue

                sequences = output.sequences
                for i in range(entity_len + args.windows):
                    output = model.generate(sequences, **generation_config)
                    values, indices = torch.topk(output.scores[0], k=args.topk)
                    if next_ in indices[0].tolist():
                        break
                    sequences = output.sequences

                if next_ not in indices[0].tolist():
                    continue

                # Construct hallucinated text
                new_sequence = sequences[0].tolist()
                new_entity_id = new_sequence[len(input_id[0]):]

                if isinstance(at_id, list):
                    all_new_text_id = input_id[0] + [at_id[0]] + new_entity_id + [at_id[0]] + last_id
                elif args.model_family == "falcon":
                    all_new_text_id = input_id[0] + [204, 43, 204] + new_entity_id + [204, 43, 204] + last_id
                else:
                    all_new_text_id = input_id[0] + [at_id] + new_entity_id + [at_id] + last_id

                mytext = tokenizer.decode(all_new_text_id).replace("<s>", "").replace("</s>", "")
                new_entity = mytext[mytext.find("@") + 1:mytext.rfind("@")].strip().lower()

                # Filter: skip if new entity overlaps with original
                if any(ee.strip() in text.lower() for ee in new_entity.split(" ")) or e.lower() in new_entity:
                    continue

                # Clean model-specific prompt artifacts
                if args.model_family == "vicuna":
                    mytext = mytext.split("ASSISTANT:")[-1].strip()
                if "chat" in args.model_family:
                    mytext = mytext.split("[/INST]")[-1].strip()

                mytexts.append(mytext)
                new_entities.append(new_entity)
                original_entity.append((e, idx))

            ret["texts"] = mytexts
            ret["new_entities"] = new_entities
            ret["original_entities"] = original_entity
            result.append(ret)

        # Save results
        output_file = os.path.join(args.output_path, f"data_{data_type}.json")
        with open(output_file, "w+", encoding='utf-8') as f:
            json.dump(result, f, indent=4)
        print(f"Saved {len(result)} samples to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate pseudo-labeled hallucination data (LLM)")
    parser.add_argument("--model_family", type=str, default="llamabase")
    parser.add_argument("--model_type", type=str, default="7b")
    parser.add_argument("--wiki_path", type=str, default="data/wiki")
    parser.add_argument("--output_path", type=str, default="data/output/llamabase7b")
    parser.add_argument("--topk", type=int, default=4, help="Top-k tokens for generation")
    parser.add_argument("--windows", type=int, default=16, help="Max iterations for next-token search")
    parser.add_argument("--gpu", type=str, default="0", help="GPU device ID")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args)
