## Labels vs. Scale: Breaking Even on Banking77 with Encoders and Decoders

How much labeled data does a small fine-tuned encoder need before it matches or beats a decoder language model on fine-grained intent classification?

We compare ModernBERT-base, fine-tuned with a classification head, against Qwen2.5-1.5B-Instruct, tested both zero-shot and fully fine-tuned (no LoRA or quantization), on the Banking77 dataset. Both models are trained on the same nested subsets, from 1 example per intent up to the full training pool, with three seeds. We also run two baselines (majority class and TF-IDF + logistic regression) and a Claude Opus 5.5 zero-shot control.

The final report is in this repository: [Labels_vs_Scale_Final_Report.pdf](Labels_vs_Scale_Final_Report.pdf)

#### Why this project?

Help desks need to work out what each customer message is asking before they can answer it. Sending every message to a large language model is easy, but it costs money per query, sends customer data outside the company, and ties you to a model you don't control. A small fine-tuned model avoids most of that, but only if you know how many labeled examples it needs.

Banking77 makes this hard in an interesting way. Its 77 intents include many close neighbours, such as card_arrival vs. card_delivery_estimate and get_physical_card vs. order_physical_card.

#### Research question

How does increasing labeled supervision affect the relative performance of an encoder and a decoder model on Banking77 intent classification?

Earlier work on Banking77 compared fine-tuned encoders with prompted LLMs (Casanueva et al., 2020; Loukas et al., 2023), and Pecher et al. (2025) looked for the break-even point across 8 text classification tasks. Edwards and Camacho-Collados (2024) fine-tune at one example per label and on the full set, and only prompt their LLaMA models. We fine-tune both models on the exact same examples at eight data sizes, test the decoder zero-shot as well, and repeat each run three times.

#### Dataset

Banking77 (Casanueva et al., 2020)

13,083 customer banking queries

77 intents

Official split: 10,003 train / 3,080 test

The training set is imbalanced (35 to 187 examples per intent); the test set has exactly 40 examples per intent

#### Models and baselines

| Role     | Model                        | How it's used                                                                                                                                                                  |
| -------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Encoder  | ModernBERT-base              | Full fine-tuning with a 77-way classification head. Three training rules: fixed3, min300 and min600. Learning rate 2e-4, chosen at k10                                          |
| Decoder  | Qwen/Qwen2.5-1.5B-Instruct   | Zero-shot, and full SFT that generates the intent name. The prompt lists all 77 intents, the loss is on the answer only, 3 epochs, learning rate 5e-5 chosen at k10            |
| Baseline | Majority class               | Predicts the most frequent intent of the training subset                                                                                                                       |
| Baseline | TF-IDF + logistic regression | scikit-learn defaults, no tuning                                                                                                                                               |
| Control  | Claude Opus 5.5              | Zero-shot with the same prompt, low thinking effort and default sampling                                                                                                       |

#### Experimental setup

Training sizes: 1, 3, 5, 10, 20 and 30 examples per intent, a proportional 50% subset (p50, 4,807 examples) and the full training pool (9,618 examples)

We stop the balanced subsets at 30 because the smallest intent has 35 training examples and 5 of them go to validation

Seeds: 3 (0, 1, 2) with a different random sample of examples for each seed

Matched data: both models train on the exact same subset files

Nested subsets: the examples at 1 per intent are included in 3, which are included in 5, and so on

Validation: a stratified slice of the training data (5 examples per intent, 385 in total), used for all tuning

Test set: held out and used only for final numbers

ModernBERT training rules: fixed3 (3 epochs at every budget), min300 (at least 300 optimizer steps, 3 to 50 epochs) and min600 (at least 600 steps)

Learning rates: ModernBERT 2e-4 and Qwen 5e-5, each chosen once at k10 by mean validation accuracy over three seeds and then kept for all budgets. min600 reuses the min300 rate

Qwen: full fine-tuning in bf16, the same prompt at training and inference, loss on the intent name only, effective batch size 16, 3 epochs, maximum length 1,024 tokens, final-epoch model

Claude Opus 5.5: zero-shot through the Anthropic API with the same prompt and matching rule, run on 2026-11-20, about $12.72 for the validation and test runs together

#### Evaluation

Main metric: accuracy

Secondary: macro-F1

Results are reported as average and spread across the three seeds

A generated answer that matches no intent counts as wrong

Success means finding the smallest number of examples per intent at which ModernBERT reliably outperforms Qwen, both zero-shot and fine-tuned. If no such point appears, that is also a result.

#### Results

Test accuracy (%), mean of three seeds:

| Model                   | k1   | k3   | k5   | k10  | k20  | k30  | p50  | full |
| ----------------------- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| ModernBERT fixed3       | 8.3  | 17.7 | 52.4 | 78.0 | 86.5 | 89.4 | 92.1 | 93.6 |
| ModernBERT min300       | 22.3 | 52.0 | 64.4 | 80.0 | 87.1 | 89.4 | 92.1 | 93.6 |
| Qwen2.5-1.5B fine-tuned | 49.3 | 64.6 | 74.4 | 83.1 | 88.0 | 90.8 | 92.4 | 93.9 |
| TF-IDF + logistic regression | 28.4 | 48.4 | 56.7 | 68.4 | 76.2 | 79.9 | 84.7 | 87.0 |

The majority-class baseline is at 1.3% at every budget. Zero-shot, Qwen reaches 42.1% and Claude Opus 5.5 reaches 88.0%.

- Fine-tuned Qwen is ahead of ModernBERT at every budget, by 27.0 points at 1 example per intent. The gap shrinks to 0.3 points from the 50% subset (93.9% against 93.6%), which is within seed noise.
- Claude Opus 5.5 reaches 88.0% with no labels. Fine-tuned Qwen matches that at 20 examples per intent, and ModernBERT passes it between 20 and 30.
- Training ModernBERT for at least 300 steps instead of a fixed 3 epochs raises it from 8.3% to 22.3% at 1 example per intent and from 17.7% to 52.0% at 3. Going to 600 steps changes little.
- For Qwen, using the same prompt at training and inference raised accuracy by up to 21 points. The error analysis shows that part of Qwen's small-budget errors are invented label names, and that at full data both models fail on the same 75 test messages, many of them overlapping or doubtful labels.

Macro-F1, the other models and the error analysis are in the report. The numbers for every model and budget are in `reports/summary_test.csv`.

#### Repository structure

```
├── data/
│   ├── preview/                      # Readable CSV previews of train and test
│   ├── raw/                          # Downloaded Banking77 files (train, test, label names)
│   └── splits/                       # Validation set, training subsets and manifest
├── scripts/
│   ├── download_data.py              # Downloads the dataset
│   ├── evaluation.py                 # Checks and scores prediction files
│   ├── predictions.py                # write_predictions + match_intent (used by every model)
│   ├── baselines.py                  # Majority-class and TF-IDF + logistic regression
│   ├── train_modernbert.py           # ModernBERT fine-tuning
│   └── diagnostics.py                # Loss and training-curve plots
├── notebooks/
│   ├── eda.ipynb                     # Exploratory data analysis
│   ├── data_splits.ipynb             # Creates the validation set and training subsets
│   ├── evaluation.ipynb              # Original evaluation notebook (logic now in scripts/evaluation.py)
│   ├── baselines.ipynb               # Runs and shows the baselines
│   ├── modernbert.ipynb              # Runs ModernBERT training on Colab
│   ├── Final_Decoder_Finetune.ipynb  # Qwen SFT training and scoring (qwen_sft)
│   ├── qwen_finetune.ipynb           # First Qwen SFT pass, superseded (qwen_sftv1, archived)
│   ├── qwen_analysis.ipynb           # Qwen SFT validation vs test accuracy by budget
│   ├── qwen_decoder_earlier.ipynb    # Early Qwen setup notebook (not used for results)
    ├── qwen_decoder.ipynb            # Qwen zero-shot run (qwen_zeroshot)
│   ├── frontier.ipynb                # Frontier-model (Claude Opus 5.5) zero-shot control
│   ├── error_analysis.ipynb          # Error analysis: Qwen SFT vs ModernBERT
│   └── results.ipynb                 # Shows the results of every model
├── frontier_backup/                  # Cached frontier-model responses and run settings
├── results/
│   ├── PREDICTION_FORMAT.md          # The format every prediction file must follow
│   ├── *_val.csv, *_test.csv         # One prediction file per run and split
│   ├── archive/                      # First Qwen SFT pass (qwen_sftv1), not scored
│   ├── pilot/                        # ModernBERT learning-rate pilot runs
│   ├── training_logs/                # ModernBERT training logs and configs per run
│   └── diagnostics/                  # Loss files that are not predictions
├── reports/
│   ├── figures/                      # Saved plots and results tables
│   ├── summary_test.csv              # Test scores per model and budget (mean and spread over seeds)
│   └── always_wrong_full_for_review.csv  # Test messages both models miss in every seed, for manual review
├── Labels_vs_Scale_Final_Report.pdf  # Final report
├── LICENSE
├── requirements.txt
├── .gitignore
└── README.md
```

## What each file does

### Scripts (`scripts/`)

- **`download_data.py`** downloads Banking77 from parquet files pinned to a specific Hugging Face commit, so we get identical data.
  - It writes `train.parquet`, `test.parquet` and `label_names.json` to `data/raw/`.
  - It does nothing if the files exist. Use `--force` to download again.
  - `--preview` also writes readable CSVs to `data/preview/`.
- **`evaluation.py`** evaluates prediction files that already exist. It never writes predictions.
  - `load_predictions` checks a file against `PREDICTION_FORMAT.md` and lists every problem found.
  - `score` computes accuracy (primary metric) and macro-F1 (secondary). An unmatched answer (`-1`) counts as wrong.
  - `per_intent`, `confusion` and `top_confusions` show where a run fails.
  - `score_all`, `summarize` and `plot_learning_curve` score every run, average over seeds and plot score against training size.
- **`predictions.py`** is what every model calls to produce its prediction file.
  - `write_predictions` writes one CSV in the shared format and re-checks it.
  - `match_intent` turns a decoder's generated text into an intent id, or `-1` if it is not exactly an intent name.
- **`baselines.py`** trains the two baselines for every budget and seed.
  - Majority class predicts the most frequent intent of the training subset.
  - TF-IDF + logistic regression uses scikit-learn defaults, with no tuning (only `max_iter=1000`).
  - Both write prediction files for val and test. TF-IDF also saves its train and validation log-loss.
- **`train_modernbert.py`** fine-tunes ModernBERT-base with a 77-way classification head for one budget and seed.
  - It supports the three training rules (fixed3, min300 and min600).
  - It writes the val and test prediction files through `predictions.py`, plus a training log and a config file for each run.
- **`diagnostics.py`** summarizes and plots the train and validation loss against training size. 

### Notebooks (`notebooks/`)

- **`eda.ipynb`** explores the data.
  - Data quality: nulls, empty texts and duplicates.
  - Class balance: 35 to 187 examples per intent in train, 40 per intent in test.
  - Query length in words and tokens.
  - Train/test overlap and label conflicts.
  - Word frequencies and the share of unseen words.
  - Which intents share vocabulary.
- **`data_splits.ipynb`** builds every training set the experiments use.
  - A validation set of 5 examples per intent (385 in total).
  - A training pool of the remaining 9,618 examples.
  - Balanced subsets with 1, 3, 5, 10, 20 and 30 examples per intent, for seeds 0, 1 and 2. They are nested within each seed.
  - A proportional subset of about 50% of the pool (4,807 examples), which contains the 30-per-intent subset.
  - Sanity checks that reload the saved files and verify counts, overlap and nesting.
- **`evaluation.ipynb`** is the original evaluation notebook. Its logic now lives in `scripts/evaluation.py`.
- **`baselines.ipynb`** is a wrapper around `baselines.py`. It runs both baselines and shows validation and test scores, the learning curve and the loss-vs-size plot.
- **`modernbert.ipynb`** runs ModernBERT training on Colab (A100).
  - It runs the learning-rate pilot at k10 for each training rule.
  - It then trains every budget and seed under fixed3, min300 and min600.
- **`qwen_decoder.ipynb`** runs Qwen zero-shot on validation and test with the 77 intent names in the prompt. It writes the `qwen_zeroshot` prediction files.
- **`Final_Decoder_Finetune.ipynb`** fine-tunes Qwen (full SFT, no LoRA) on every budget and seed, with the same prompt as zero-shot and the loss on the intent name only. Each trained model is scored on validation and test, and writes the `qwen_sft` prediction files. It includes the learning-rate pilot at k10.
- **`qwen_finetune.ipynb`** is the first Qwen SFT pass, trained without the intent list in the prompt. It was replaced by `Final_Decoder_Finetune.ipynb`; its predictions are kept as `qwen_sftv1` in `results/archive/`.
- **`qwen_analysis.ipynb`** compares Qwen SFT validation and test accuracy by budget.
- **`frontier.ipynb`** runs Claude Opus 5.5 zero-shot on validation and test, with the same prompt and `match_intent` as Qwen.
  - It writes the `frontier` prediction files and saves the run details (settings, token counts and cost).
  - Responses are cached in `frontier_backup/`, so a run can resume after an interruption.
  - It needs an Anthropic API key, which we kept in Colab Secrets.
- **`error_analysis.ipynb`** compares the mistakes of Qwen SFT and ModernBERT (min300) at 5 examples per intent and the full pool: weakest intents (TP/FP/FN/F1), most confused pairs, decoder answers that are not an intent (including the frontier model), similarity of mistaken intent names, and test messages both models miss in every seed.
- **`results.ipynb`** only displays results. It scores every prediction file in `results/` and shows the summary table, a check of which runs exist, learning curves, error analysis of one run, and validation scores.

### Data and results

- **`data/raw/`** holds the downloaded files. Nothing here is edited.
- **`data/splits/`** holds the files made by `data_splits.ipynb`:
  - `val.parquet` and `full_train.parquet` (the training pool)
  - `train_k{k}_seed{s}.parquet` (balanced subsets)
  - `train_p50_seed{s}.parquet` (proportional subset)
  - `manifest.json` (settings and sizes)
- **`data/README.md`** describes the dataset: source, license, columns and notes.
- **`results/PREDICTION_FORMAT.md`** defines the prediction files: file name, columns, allowed values and rules.
- **`results/*_val.csv` and `*_test.csv`** are the prediction files, one per model, budget, seed and split, named `{model}_{budget}_seed{seed}_{split}.csv`.
  - The model names are `majority`, `tfidf_lr`, `modernbert` (fixed3), `modernbert_min300`, `modernbert_min600`, `qwen_zeroshot`, `qwen_sft` and `frontier`.
- **`results/pilot/`** holds the ModernBERT learning-rate pilot runs (k10, five learning rates).
- **`results/training_logs/`** holds the ModernBERT training logs and config files, one set per run.
- **`results/diagnostics/`** holds files that are not predictions, such as `tfidf_lr_loss_by_budget.csv`. It is kept separate so the scorer does not read them.
- **`results/archive/`** holds the first Qwen SFT pass (`qwen_sftv1`). The scorer does not read subfolders, so these files are not in any table.
- **`frontier_backup/`** holds the cached Claude Opus 5.5 responses and the run settings.
- **`reports/summary_test.csv`** has the test scores for every model and budget, as mean and spread over the three seeds.
- **`reports/always_wrong_full_for_review.csv`** lists the 75 test messages both models get wrong in every seed at the full pool, with an empty `judgment` column for manual review.
- **`reports/figures/`** holds the saved plots and results tables.

### Other

- **`Labels_vs_Scale_Final_Report.pdf`** is the final report.
- **`requirements.txt`** lists the Python packages needed.
- **`.gitignore`** lists files that should not be committed.

## How to run

```bash
# Install packages, then download the data
pip install -r requirements.txt
python scripts/download_data.py

# Run notebooks/eda.ipynb (optional), then notebooks/data_splits.ipynb

# Run the baselines (or run notebooks/baselines.ipynb, which does the same)
python scripts/baselines.py

# Look at the results
# Open notebooks/results.ipynb
```

The ModernBERT, Qwen and frontier-model runs were trained from Colab and write prediction files through `scripts/predictions.py`. The run order is:

1. `notebooks/modernbert.ipynb` (learning-rate pilot, then all budgets and seeds)
2. `notebooks/qwen_decoder.ipynb` (zero-shot), then `notebooks/Final_Decoder_Finetune.ipynb` (fine-tuning)
3. `notebooks/frontier.ipynb`
4. `notebooks/results.ipynb`, then `notebooks/error_analysis.ipynb`

