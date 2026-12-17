# nlp_cw_group3

Repository for shared work on 6CCSANLP coursework.

**Repository:** https://github.com/s1bsa/nlp_cw_group3

## Setup / Install

Create virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate # On Windows .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Go to KEATS and download the `hotpot_dev_fullwiki_v1.json` file and move it into the data directory.
Open `.env` and replace `<your-api-key>` with your own Mistral API key.

## BM25 index

The `bm25_single_hop`, `bm25_multi_hop` and `bm25_multi_hop_no_bridge` experiments retrieve paragraphs from a BM25 index over Wikipedia instead of using the question's own `context`. Build the index once before running them. It is saved to `./data/bm25_index` and is not committed to git.

Build the index:

```bash
python3 -m scripts.build_bm25_index --from-dataset
```

## Development

Run the experiment on the dev set, evaluate its predictions and save the results to `./results`:

```bash
python3 -m scripts.run --help                              # List the experiments and options
python3 -m scripts.run --experiment zero_shot              # All questions using zero_shot experiment
python3 -m scripts.run --experiment zero_shot --n 3        # First 3 questions only
python3 -m scripts.run --experiment zero_shot --workers 4  # 4 questions answered in parallel
```

## Evaluation

Run the evaluation script

```bash
python3 scripts/hotpot_evaluate_v1.py <path_to_prediction> ./data/hotpot_dev_fullwiki_v1.json
```

### Analysis of results
```bash
python3 -m scripts.analyse_predictions
```
