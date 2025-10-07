# Sentiment-Driven Text Generator

An interactive app that generates a paragraph aligned with the sentiment of your prompt (positive, neutral, or negative). Detect sentiment automatically or choose it manually, then craft coherent text using a lightweight language model.

## Features
- Automatic sentiment detection with fallback handling for 2-class and 3-class models
- Text generation guided by the target sentiment via prompt conditioning
- Classifier-guided re-ranking of multiple candidates for better alignment
- Streamlit UI with controls for sentiment, length, diversity, and sampling
- Reproducibility via optional random seed

## Tech Stack
- Python, Hugging Face Transformers, PyTorch
- Models:
  - Sentiment: `cardiffnlp/twitter-roberta-base-sentiment-latest` (fallback to default `sentiment-analysis` pipeline)
  - Generation: `gpt2` (small; CPU-friendly)
- UI: Streamlit

## Quickstart

### 1) Environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run the app
```bash
streamlit run app.py
```

Open the provided local URL in your browser.

### 3) CLI usage (optional)
```bash
python sentiment_text_generator.py --prompt "The new policy" --sentiment positive --words 120
```

## How It Works
1. Detect sentiment of the input using a pre-trained classifier. If the classifier is binary (pos/neg), a neutral confidence is synthesized when uncertainty is high.
2. Construct a conditioned prompt that asks the LM to write a coherent paragraph with the target sentiment and approximate length.
3. Sample multiple candidates with temperature/top-p; trim to approximate word count.
4. Re-score candidates with the sentiment classifier; pick the highest-aligned one.

## Design Choices and Rationale
- Use of small, widely available models to keep setup simple and portable. You can swap models via code if you have a GPU:
  - Change generation model in `_get_text_generation_pipeline(model_name=...)`.
  - Replace the sentiment model name in `_get_sentiment_pipeline_preferred()`.
- Neutral handling is important because many off-the-shelf sentiment models are binary; we approximate neutrality when pos/neg are close.
- Re-ranking by classifier helps steer samples toward the desired sentiment without complex fine-tuning.

## Configuration
Tune in the UI sidebar or via CLI flags:
- `desired_word_count` — target words for the paragraph
- `num_candidates` — number of generation samples to consider
- `temperature` and `top_p` — sampling controls
- `seed` — set for reproducibility

## Dataset Notes
This project relies on pre-trained models from Hugging Face; no custom dataset is required. If you want to fine-tune:
- Sentiment: use datasets like `tweet_eval`, `SST-2`, or `financial_phrasebank`.
- Generation: prepare an instruction-style dataset pairing topics with sentiment-specific paragraphs.

## Challenges
- Ensuring strong sentiment alignment with small models; addressed via candidate re-ranking.
- Handling variance in sentiment label spaces across models; solved by label normalization and heuristics.
- Keeping lengths approximate without excessive truncation; we use token budgeting + word-level trimming.

## Deployment
- Streamlit Cloud: push repo and select `streamlit run app.py`.
- Heroku (container approach recommended): create a Dockerfile that installs `requirements.txt` and starts `streamlit run app.py`.
- Netlify for frontends is possible, but here the app is Python/Streamlit so prefer Streamlit Cloud.

## Repository Structure
```
├── app.py                         # Streamlit frontend
├── sentiment_text_generator.py    # Sentiment detection and text generation
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## Privacy & Safety
- Prompts are processed locally and via downloaded open models. Review generated text; it may be factually incorrect or biased.

## License
MIT
