<p align="center">
  <img src="logo_full.png" alt="PAF-IAST logo" width="600">
</p>

<h1 align="center">Roman Urdu Subword Tokenizers</h1>

<p align="center">
  <b>Benchmarking Byte-Pair Encoding (BPE) vs. WordPiece on Non-Standardized Romanized Scripts: A Roman Urdu Case Study</b><br>
  Natural Language Processing course project, Pak-Austria Fachhochschule: Institute of Applied Sciences and Technology
</p>

---

## Overview

Roman Urdu is Urdu written in the Latin script. It is widely used on social media and in chat apps, but it has no standard spelling. The same word appears in many forms:

| Meaning | Spelling variants |
|---------|-------------------|
| what    | `kya`, `kia`, `kyaa` |
| no      | `nahi`, `nahin`, `nai` |
| is      | `hai`, `hay`, `he` |

This variation makes the vocabulary large and sparse, so word-level models see many out-of-vocabulary (OOV) words. Subword tokenizers split rare words into smaller, frequent pieces. This project compares the two most common subword algorithms, **BPE** and **WordPiece**, on Roman Urdu text.

Neither algorithm connects the spellings of a word, so a sentiment model can change its answer when only the spelling changes. We built a **spelling fixer** that learns spelling groups from unlabeled text. It cuts these changed answers by about half (7.4% to 3.2% when half of the respellable words are respelled).

## Research Questions

1. Which algorithm, BPE or WordPiece, gives lower OOV rate and fertility on Roman Urdu?
2. How does vocabulary size change the results for each algorithm?
3. Which algorithm splits spelling variants of the same word more consistently?
4. Do differences in tokenization quality affect downstream sentiment classification?
5. Can a spelling fixer learned from unlabeled text make sentiment predictions more stable when the spelling changes?

## Dataset

[Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set) from the UCI Machine Learning Repository. It has about 20,000 social media sentences, each labeled positive, negative or neutral.

## Method

1. **Preprocess:** lowercase, remove URLs, mentions, emojis and duplicates. Split 80% train and 20% test.
2. **Train tokenizers:** BPE and WordPiece at vocabulary sizes 1k, 4k, 8k and 16k (8 tokenizers in total).
3. **Intrinsic evaluation** on the test split:
   - Unknown-token (`[UNK]`) rate
   - Fertility (subword tokens per word)
   - Proportion of words split into two or more tokens
   - Compression (characters per token)
4. **Spelling-variant consistency:** Jaccard similarity between the token sequences of spelling variants.
5. **Downstream evaluation:** TF-IDF and Logistic Regression sentiment classifier on each tokenizer's output. Report accuracy and macro F1.
6. **Spelling fixer:** join two spellings when they have the same consonants, a small spelling distance and similar neighboring words. The most common spelling wins.
7. **Robustness test:** respell the test comments and count how many predictions change, with and without the fixer.

## Tech Stack

- Python 3
- [HuggingFace `tokenizers`](https://github.com/huggingface/tokenizers)
- `pandas`, `scikit-learn`, `matplotlib`
- Jupyter Notebook (no GPU needed)

## Key Results

| Tokenizer | Fertility | Words split (%) | Variant consistency | Macro F1 (%) |
|-----------|-----------|-----------------|---------------------|--------------|
| BPE 1k | 1.685 | 43.33 | 0.10 | 58.95 |
| BPE 4k | 1.319 | 23.59 | 0.07 | 63.01 |
| BPE 16k | 1.127 | 10.31 | 0.05 | 63.26 |
| WordPiece 1k | 1.807 | 47.44 | 0.14 | 58.98 |
| WordPiece 4k | 1.365 | 25.97 | 0.07 | 63.37 |
| WordPiece 16k | 1.142 | 11.41 | 0.06 | 62.63 |
| Word-level baseline | – | – | – | 63.13 |

- BPE fragments words slightly less than WordPiece at every vocabulary size.
- Vocabulary size matters much more than the algorithm.
- Neither algorithm groups spelling variants. Frequent variants (`nahi`, `nahin`, `nai`, `nhi`) each become separate whole tokens.
- From 4k upward, all tokenizers match the word-level baseline on sentiment classification.

### Better sentiment classifier

The classifier above is kept simple on purpose. `classifiers.py` tests stronger ones on the same split:

| Model | 3-class accuracy | Positive/negative accuracy |
|-------|------------------|----------------------------|
| Word unigrams + Logistic Regression (baseline) | 64.78% | 78.04% |
| Word 1-2 grams + LinearSVC | 65.96% | 79.80% |
| Character 2-5 grams + LinearSVC | 66.24% | 80.07% |
| **Word 1-2 + character 2-5 grams + LinearSVC** | **67.93%** | **80.70%** |

Character n-grams help because spelling variants like `kya` and `kia` share letters. The 3-class task stays under 70% because neutral overlaps both sides and many dataset labels are noisy.

### Spelling fixer

`normalize.py` learns 4,591 word groups from the training text and reduces the vocabulary from 27,688 to 20,719 words. On held-out spelling pairs it joins 25 of 54 (46%).

Share of predictions that change when half of the respellable words are respelled:

| Test | Without fixer | With fixer |
|------|---------------|------------|
| 3-class, spellings from the data | 7.4% | **3.2%** |
| 3-class, rule-made spellings | 7.9% | **5.3%** |
| Positive/negative, spellings from the data | 4.5% | **2.4%** |
| Positive/negative, rule-made spellings | 5.2% | **3.5%** |

![Changed predictions against share of respelled words](results/robustness.png)

Accuracy on the original comments stays about the same: 67.9% to 68.5% (3-class) and 80.7% to 81.2% (positive/negative). Both changes are within the margin of error.

**Known limits**

- `nai` and `nahin` are not joined to `nahi` yet, and `kya` ("what") is wrongly changed to `kiya` ("did").
- "acha nahi tha" ("it was not good") is still predicted positive. A separate negation rule (`negation.py`) fixes this sentence but gives no gain on the test comments by itself, so the demo does not use it.
- The respellings are made by a program, and we use one dataset and one train/test split.

Full tables, 8k results and plots are in `results/`, `results.ipynb` and `report.pdf`.

## How to Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python test_run.py     # quick checks of the metric functions
python classifiers.py  # compares sentiment classifiers, writes results/classifiers.csv
python run.py          # downloads data, trains 8 tokenizers, writes results/ (about 2 minutes on CPU)
python normalize.py    # trains the spelling fixer and prints its groups and held-out score
python negation.py     # tests the negation rule, writes results/negation.csv
python robustness.py   # respelling test, writes results/robustness.csv and plot (a few minutes)
jupyter notebook results.ipynb
```

### Interactive demo

```bash
python demo.py         # needs run.py and robustness.py results; takes up to a minute to start
```

Open http://localhost:8000 and paste many comments, or choose a `.txt` or `.csv` file. The demo fixes the spelling, underlines every change, labels each comment and shows totals. Open http://localhost:8000/?sample=1 to start with sample comments.

Below that, type one sentence to see how BPE and WordPiece cut it at each vocabulary size.

Build the report with `pdflatex report.tex` (run twice).

Note: WordPiece training in the `tokenizers` library is not fully deterministic, so WordPiece numbers can change slightly between runs. BPE results are identical on every run.

## Repository Structure

```
.
├── run.py            # Full pipeline: data, tokenizers, metrics, plots
├── classifiers.py    # Stronger sentiment classifiers (3-class and 2-class)
├── normalize.py      # Spelling fixer
├── negation.py       # Negation rule (tested, not used in the demo)
├── robustness.py     # Respelling test with and without the fixer
├── test_*.py         # Checks for each part
├── results.ipynb     # Results tables, plots and example tokenizations
├── demo.py / demo.html  # Interactive demo (http://localhost:8000)
├── requirements.txt
├── results/          # CSV tables, plots, trained tokenizers
├── report.tex/pdf    # Final report
├── presentation_v2.pptx  # Slides
├── logo_full.png     # University logo
└── data/             # Dataset, downloaded by run.py (not committed)
```

## Project Status

- [x] Project proposal
- [x] Data download and preprocessing
- [x] Tokenizer training
- [x] Intrinsic evaluation
- [x] Spelling-variant analysis
- [x] Downstream classification
- [x] Spelling fixer and robustness test
- [x] Final report

## References

- R. Sennrich, B. Haddow, A. Birch. *Neural Machine Translation of Rare Words with Subword Units.* ACL 2016.
- M. Schuster, K. Nakajima. *Japanese and Korean Voice Search.* ICASSP 2012.
- J. Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
- P. Rust et al. *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models.* ACL 2021.
- Z. Sharf. *Roman Urdu Data Set.* UCI Machine Learning Repository, 2018.
