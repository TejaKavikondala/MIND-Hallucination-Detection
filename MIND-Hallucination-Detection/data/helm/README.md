# HELM Benchmark Data

**HELM (Hallucination Evaluation for multiple LLMs)** benchmark dataset.

## Structure

```
helm/
├── data/                          # Generated text + human labels
│   └── {model_name}/data.json
├── hd/                            # Internal states (download separately)
│   └── {model_name}/hd.json
├── prompt_mapping.txt             # Prompt-to-Wikipedia-ID mapping
└── README.md                      # This file
```

## Download Hidden States

The hidden states file (~2.3GB) exceeds GitHub's file size limit.
Download from Google Drive:

**https://drive.google.com/file/d/1yqVa5yCaRDBsgX0wRfnyR8Ed-6YUoz_O/view?usp=sharing**

After downloading, unzip into this directory:
```bash
unzip hd.zip -d ./
```

## Data Format

### data.json
```json
{
    "wiki_passage_id": {
        "prompt": "The prompt provided to the LLM",
        "sentences": [
            {"sentence": "Generated text...", "label": 0},
            {"sentence": "Hallucinated text...", "label": 1}
        ]
    }
}
```

### hd.json
```json
{
    "wiki_passage_id": {
        "sentences": [
            {
                "hd_last_token": [...],
                "hd_last_mean": [...],
                "probability": [...],
                "entropy": [...]
            }
        ]
    }
}
```

## Models Included

- Falcon-40B
- GPT-J-6B
- LLaMA-2-Base-7B
- LLaMA-2-Chat-7B
- LLaMA-2-Chat-13B
- OPT-6.7B
