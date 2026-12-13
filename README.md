# nlp_cw_group3

Repository for shared work on 6CCSANLP coursework.

## Setup / Install

Create virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate # On Windows .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Go to KEATS and download the `hotpot_dev_fullwiki_v1.json` file and move it into the data directory.
Open `.env` and replace `<your-api-key>` with your own Mistral API key:.

## Evaluation

Run the evaluation script

```bash
python3 scripts/hotpot_evaluate_v1.py <path_to_prediction> ./data/hotpot_dev_fullwiki_v1.json
```

## Development

Run the zero-shot agent on the dev set, evaluate its predictions and save the results to `./results`:

```bash
python3 -m scripts.run          # All questions
python3 -m scripts.run --n 3    # First 3 questions only
```
