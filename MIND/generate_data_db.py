import os

# --------------------------------------------- #
# Set the GPU device for computation
os.environ["CUDA_VISIBLE_DEVICES"] = "7"

# Define model type and paths for data and output
model_type = "distilbert-base-uncased"
model_family = "distilbert"
wiki_path = "./auto-labeled/wiki"
output_path = f"./auto-labeled/output/{model_family}{model_type}"

# Parameters for token generation
topk_first_token = 4
windows = 16
# --------------------------------------------- #

# Set top-k value for next token selection
topk_next_token = topk_first_token

# Import necessary libraries
import torch
from utils.model import get_model  # Custom utilities for loading models
from utils.gen import chat_change_with_answer  # Custom utilities for chat handling
from tqdm import tqdm  # Progress tracking
import json
import spacy  # For Named Entity Recognition (NER)
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Load tokenizer and model
tokenizer = DistilBertTokenizer.from_pretrained(model_type)
model = DistilBertForSequenceClassification.from_pretrained(model_type, num_labels=2)

# Configuration for text generation
generation_config = {
    "max_length": 512,  # Maximum length of generated text
    "do_sample": False,  # Disable sampling for deterministic output
}

# Create output directory if it doesn't exist
if not os.path.exists(output_path):
    os.mkdir(output_path)

# Determine the tokenization style based on the model family
if "llama" in model_family or "baichuan" in model_family:
    st = "▁"  # Used for specific tokenization styles
else:
    st = "Ġ"

# Load the spaCy model for Named Entity Recognition
nlp = spacy.load('en_core_web_sm')
prompt_chat = []  # Placeholder for chat prompts

# Helper function to remove substrings that are contained within other strings
def delete_substrings(lst):
    substrings = []
    lst = list(set(lst))
    for s in lst:
        if any(s in o for o in lst if o != s):
            substrings.append(s)
    for s in substrings:
        lst.remove(s)
    return lst

# Function to find boundaries of words/entities in a text
def find_boundaries(text, words):
    boundaries = []
    for word in words:
        start = 0
        ntext = text
        while True:
            start = ntext.find(word)
            if start == -1:
                break
            end = start + len(word) - 1
            # Adjust boundaries to include full words
            while start > 0 and ntext[start-1] != " ":
                start -= 1
            while end < len(ntext)-1 and ntext[end+1] != " ":
                end += 1
            boundaries.append("".join([ntext[i] for i in range(start, end+1)]))
            ntext = ntext[end+1:]
    return boundaries

# Extract named entities from a text using spaCy
def get_entities(text):
    entities_ = list(set([str(e) for e in nlp(text).ents]))
    entities_ = find_boundaries(text, entities_)
    entities = delete_substrings(entities_)
    all_entities = []
    for i in range(len(text)):
        for e in entities:
            if text[i:].startswith(e):
                all_entities.append((e, i))
    return all_entities

# Function to find the first and next tokens for an entity
def find_first_and_next_token(text, e, idx, input_id, prompt=""):
    # Add placeholder `@` to the entity for token tracking
    new_text = f"{text[:idx].strip()} {text[idx:].replace(e, e + ' @', 1).strip()}"
    new_input_id = tokenizer(prompt + new_text.strip(), return_tensors='pt')['input_ids'].tolist()[0]
    for i in range(len(input_id[0])):
        if input_id[0][i] != new_input_id[i]:
            return []
    
    # Handle token matching and selection based on model family
    first_token = new_input_id[len(input_id[0])]
    at_position = new_input_id.index(732) if 732 in new_input_id else len(new_input_id) - 1
    if at_position == len(new_input_id) - 1:
        return []
    next_token = new_input_id[at_position + 1]
    return [first_token, next_token, at_position - len(input_id[0]), new_input_id[at_position + 1:]]

# Function to generate a prompt for the Vicuna model
def vicuna_prompt(title):
    return f"A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.\n\nUSER: Question: Tell me something about {title}.\nAnswer: \nASSISTANT: "

# Function to generate a prompt for chat models
def chat_prompt(title):
    return [{"role": "user", "content": f"Question: Tell me something about {title}.\nAnswer: "}]

# Process datasets: train, valid, test
for data_type in ["train", "valid", "test"]:
    result = []  # Store results for the current dataset

    # Load the dataset
    with open(f"{wiki_path}/wiki_{data_type}.json", encoding='utf-8') as f:
        data = json.load(f)

    for ii, d in tqdm(enumerate(data)):
        text = " ".join(d["sentences"][:2])  # Combine the first two sentences
        entities_ = get_entities(text)  # Extract entities
        
        entities = []
        idx_ = []
        for e in entities_:
            if e[1] not in idx_:
                idx_.append(e[1])
                entities.append(e)
    
        mytexts = []
        new_entities = []
        original_entity = []
        ret = {
                "original_text": text,
                "title": d["title"]
            }
        prompt_chat = chat_prompt(d["title"])  # Generate chat prompt
        
        for e, idx in entities:
            if idx == 0 or e in d["title"]:
                continue
            
            input_id = tokenizer(text[:idx].strip(), return_tensors='pt')['input_ids'].tolist()
            tokens = find_first_and_next_token(text, e, idx, input_id)

            if not tokens:
                continue
            
            # Retrieve tokens for generation
            first_, next_, entity_len, last_id = tokens
        
            output = model.generate(torch.tensor(input_id).to(model.device), **generation_config)
            values, indices = torch.topk(output.scores[0], k=topk_first_token)
            if first_ in indices[0].tolist():
                continue
            sequences = output.sequences
            for i in range(entity_len + windows):
                output = model.generate(sequences, **generation_config)
                values, indices = torch.topk(output.scores[0], k=topk_next_token)
                if next_ in indices[0].tolist():
                    break
                sequences = output.sequences
            if next_ not in indices[0].tolist():
                continue
            
            # Decode and clean the output text
            new_sequence = sequences[0].tolist()
            new_entity_id = new_sequence[len(input_id[0]):]
            mytext = tokenizer.decode(new_sequence).replace("<s>", "").replace("</s>", "")
            mytexts.append(mytext)
        
        # Store processed results
        ret["texts"] = mytexts
        result.append(ret)
    
    # Save the results to a JSON file
    with open(f"{output_path}/data_{data_type}.json", "w+", encoding='utf-8') as f:
        json.dump(result, f, indent=4)
