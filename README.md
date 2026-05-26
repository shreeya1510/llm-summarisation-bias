# ACL Submission Code

Code and results for our paper on LLM-based survey summarisation and topic distribution estimation.

## What this repo contains

- **shared/** — core utilities: LLM client, summariser, judge and domain topic definitions
- **data/** — synthetic topic banks for all 50 domains and real-world topic banks for airlines, hotels, laptops and restaurants
- **results/** — JSON result files for all experiments
- **plots/** — plotting scripts and generated figures used in the paper
- **requirements.txt** — Python dependencies

## Experiments

| Folder | Description |
|--------|-------------|
| `results/main_exp/` | Main experiment across 50 domains. Three conditions: with summary + same-model judge, with summary + fixed judge, no summary baseline |
| `results/exp3_review_count/` | Effect of review count (20, 40, 80, 160 reviews) on prediction accuracy |
| `results/exp4_omitted_topics/` | Hallucination test — one topic is withheld from the ground truth |
| `results/exp8_skewed_topics/` | Non-uniform topic distributions (skewed ground truth) |
| `results/exp_incremental_skew/` | Incremental skew from balanced to model-predicted distribution across α = 0.00 to 1.00 |
| `results/frontier_model/` | GPT-5.4 (frontier) vs GPT-5.4-mini comparison |
| `results/real_data_validation/` | Validation on real review datasets from HuggingFace |

## Setup

```bash
pip install -r requirements.txt
```

You will need an OpenAI API key (and optionally a Together AI key for open-source models). Create a `.env` file in the root:

```
OPENAI_API_KEY=your_key_here
TOGETHER_API_KEY=your_key_here
```

## Reproducing results

Each experiment folder has a `run_*.py` script. For example, to reproduce the main experiment:

```bash
python results/main_exp/run_same_judge_simple.py
```

LLM-generated summaries are not included in this repo to keep file sizes manageable. The run scripts will generate them automatically on first run and cache them locally.

## Generating plots

All plotting scripts are in `plots/`. Each script is self-contained and reads from the `results/` directory:

```bash
python plots/emp-eval-plot.py
python plots/exp8-skewed-plot.py
# etc.
```

## Data sources

Real-world review data is loaded directly from HuggingFace at runtime:

- **Restaurants and Laptops** — `Akash092003/ABSA-alpaca-SemEval2014Task4`
- **Hotels** — `srinivasbilla/semeval-2016-absa-reviews-english-translated-resampled`
- **Airlines** — `Alisairlines/Airline_Reviews`
