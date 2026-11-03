# RecipeLM: Recipe Generation & Menu Design

An end-to-end toolkit for **recipe generation from ingredients** and **intelligent menu design** using classical seq2seq models, LoRA-finetuned LLMs, and retrieval-augmented generation (RAG).

## Features

- **Seq2Seq Recipe Generation** -- Train RNN encoder-decoder models (with and without Bahdanau attention) from scratch to generate cooking instructions from ingredient lists.
- **LoRA-Finetuned LLMs** -- Parameter-efficient fine-tuning of T5 and GPT-2 using Low-Rank Adaptation for high-quality recipe generation.
- **RAG Menu Designer** -- Retrieve relevant recipes from a large corpus via dense embeddings (FAISS), then generate structured multi-dish menus with dietary/cultural constraints using a free LLM API (Groq).
- **LLM-as-Judge Evaluation** -- Automated evaluation of generated menus on constraint satisfaction, ingredient faithfulness, culinary coherence, and bias using LLM judges.

## Project Structure

```
.
├── recipe_generation.ipynb   # Main notebook with all experiments
├── Cooking_Dataset/          # Recipe dataset (train/dev/test splits) -- not tracked
│   ├── train.csv
│   ├── dev.csv
│   └── test.csv
├── checkpoints/              # Training logs, metrics, checkpoints -- created at runtime
├── models/                   # Saved LoRA adapter weights (T5, GPT-2) -- created at runtime
├── outputs/                  # Predictions, metrics, figures -- created at runtime
├── requirements.txt
└── LICENSE
```

Only `recipe_generation.ipynb`, `requirements.txt` and `LICENSE` are tracked. `Cooking_Dataset/`,
`checkpoints/`, `models/` and `outputs/` are listed in `.gitignore`: the last three are produced by
running the notebook, and the dataset has to be supplied by the user before the first run.

## Data

The notebook expects `Cooking_Dataset/train.csv`, `Cooking_Dataset/dev.csv` and
`Cooking_Dataset/test.csv` next to the notebook, each with an ingredient column and an instruction
column. The CSVs are not redistributed here; the notebook raises an explicit error if the directory
is missing.

## Installation

```bash
pip install -r requirements.txt
```

For the RAG pipeline, you'll also need a [Groq API key](https://console.groq.com/docs/quickstart):

```bash
export GROQ_API_KEY="your-key-here"
```

## Quick Start

Open the notebook to run the full pipeline:

```bash
jupyter notebook recipe_generation.ipynb
```

The notebook walks through:

1. **Data Preprocessing** -- Tokenization, vocabulary construction, and dataset preparation.
2. **Baseline RNN** -- Encoder-decoder GRU with teacher forcing and early stopping.
3. **Attention RNN** -- Bahdanau attention mechanism implemented from scratch.
4. **T5 + LoRA** -- Fine-tuning `t5-small` with three LoRA configurations.
5. **GPT-2 + LoRA** -- Decoder-only fine-tuning with greedy and beam search decoding.
6. **RAG Menu Designer** -- Dense retrieval + LLM-based menu generation with judge evaluation.

## Results

| Model | BLEU-4 | METEOR | BERTScore |
|-------|--------|--------|-----------|
| Baseline RNN | 0.0294 | 0.1523 | 0.8547 |
| Attention RNN | 0.0076 | 0.0546 | 0.7223 |
| T5 + LoRA | 0.0283 | 0.1305 | 0.8718 |
| GPT-2 + LoRA | 0.0203 | 0.1422 | 0.8335 |

## Evaluation Metrics

All recipe generation models are evaluated using:
- **BLEU-4** -- N-gram precision
- **METEOR** -- Alignment-based metric with synonyms and stemming
- **BERTScore** -- Contextual embedding similarity

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
