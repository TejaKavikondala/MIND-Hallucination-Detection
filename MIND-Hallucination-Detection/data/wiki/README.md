# Wikipedia Training Data

This directory should contain the Wikipedia source data files used for
pseudo-label generation.

## Required Files

- `wiki_train.json` — Training split
- `wiki_valid.json` — Validation split
- `wiki_test.json` — Test split

## Data Format

Each file is a JSON list of articles:

```json
[
    {
        "title": "Albert Einstein",
        "sentences": [
            "Albert Einstein was a German-born theoretical physicist.",
            "He is widely held to be one of the greatest physicists of all time.",
            "Einstein is best known for developing the theory of relativity."
        ]
    }
]
```

## Generating from WikiText-103

If you need to regenerate the data:

```python
from datasets import load_dataset
import json

wiki = load_dataset("wikipedia", "20220301.en", split="train[:10000]")
# Process into the required format...
```
