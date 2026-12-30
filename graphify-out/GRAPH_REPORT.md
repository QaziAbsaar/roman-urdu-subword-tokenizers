# Graph Report - NLP_project  (2026-12-29)

## Corpus Check
- 12 files · ~24,623 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 220 nodes · 435 edges · 7 communities
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 40 edges (avg confidence: 0.83)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `ee536fbe`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Final Report: Benchmarking BPE vs WordPiece on Roman Urdu
- run.py
- normalize.py
- robustness.py
- clean
- plot
- demo.py

## God Nodes (most connected - your core abstractions)
1. `load_data()` - 19 edges
2. `split()` - 17 edges
3. `Final Report: Benchmarking BPE vs WordPiece on Roman Urdu` - 14 edges
4. `Normalizer` - 13 edges
5. `tasks()` - 11 edges
6. `evaluate()` - 11 edges
7. `variant_consistency()` - 11 edges
8. `intrinsic()` - 10 edges
9. `plot()` - 10 edges
10. `main()` - 9 edges

## Surprising Connections (you probably didn't know these)
- `intrinsic()` --implements--> `Continued Words Metric (% words split into 2+ tokens)`  [INFERRED]
  run.py → results/continued_words.png
- `intrinsic()` --implements--> `Fertility (tokens per word)`  [INFERRED]
  run.py → results/fertility.png
- `UCI Roman Urdu Data Set` --shares_data_with--> `load_data()`  [INFERRED]
  README.md → run.py
- `load_data()` --references--> `pandas`  [INFERRED]
  run.py → requirements.txt
- `Preprocessing (lowercase, strip URLs/mentions/emojis, dedupe, 80/20 split)` --implements--> `clean()`  [INFERRED]
  README.md → run.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Intrinsic tokenization metrics (Rust et al.)** — readme_unk_rate, readme_fertility, readme_continued_words, readme_compression [EXTRACTED 1.00]
- **Tokenizer fragmentation vs vocab size comparison** — results_continued_words_bpe_tokenizer, results_continued_words_wordpiece_tokenizer, results_continued_words_vocabulary_size, results_continued_words_continued_words_metric [EXTRACTED 1.00]
- **Tokenizer fertility comparison across vocab sizes** — results_fertility_bpe_tokenizer, results_fertility_wordpiece_tokenizer, results_fertility_vocabulary_size, results_fertility_fertility_metric [EXTRACTED 1.00]
- **Tokenizer comparison on Macro F1 across vocab sizes** — results_macro_f1_bpe_tokenizer, results_macro_f1_wordpiece_tokenizer, results_macro_f1_word_level_baseline, results_macro_f1_vocabulary_size [EXTRACTED 1.00]
- **BPE vs WordPiece Variant Consistency Comparison** — results_variants_bpe_series, results_variants_wordpiece_series, results_variants_mean_jaccard_metric [EXTRACTED 1.00]
- **Tokenizer evaluation pipeline** — readme_preprocessing, readme_tokenizer_training, readme_intrinsic_evaluation, readme_variant_consistency, readme_downstream_evaluation [EXTRACTED 1.00]
- **Subword alone does not fix spelling variation** — report_variant_inconsistency, readme_spelling_variation, report_spelling_normalization, report_figure_variant [INFERRED 0.85]

## Communities (7 total, 0 thin omitted)

### Community 0 - "Final Report: Benchmarking BPE vs WordPiece on Roman Urdu"
Cohesion: 0.09
Nodes (31): Byte-Pair Encoding (BPE), Compression (characters per token), Proportion of Words Split (Continued Words), Devlin et al. 2019 - BERT, Fertility (subword tokens per word), Intrinsic Evaluation, Key Results, Pak-Austria Fachhochschule: Institute of Applied Sciences and Technology (+23 more)

### Community 1 - "run.py"
Cohesion: 0.11
Nodes (25): io, Jaccard Similarity, Roman Urdu, Spelling Variation / Non-Standardized Orthography, Tokenizer Training (BPE & WordPiece at 1k/4k/8k/16k), Spelling-Variant Consistency (Jaccard), HuggingFace tokenizers, BPE Variant Consistency Series (+17 more)

### Community 2 - "normalize.py"
Cohesion: 0.10
Nodes (28): collections, itertools, context_vectors(), distance(), ending(), key(), main(), nasal() (+20 more)

### Community 3 - "robustness.py"
Cohesion: 0.10
Nodes (29): matplotlib, matplotlib_pyplot, re, alternatives(), bootstrap(), by_rule(), common_words(), evaluate() (+21 more)

### Community 6 - "clean"
Cohesion: 0.16
Nodes (13): BaseHTTPRequestHandler, analyze(), analyze_batch(), check_comments(), fix_spelling(), Handler, label_all(), Label every comment and add up the labels. Percentages are of the comments that… (+5 more)

### Community 8 - "plot"
Cohesion: 0.08
Nodes (30): Downstream Sentiment Classification (TF-IDF + Logistic Regression), Word-Level Baseline Classifier, Figure 3: Macro F1 vs vocab size with baseline, Figure 2: Mean variant consistency vs vocab size, Macro F1 / Accuracy, Recommendation: 4k-8k vocabulary, Spelling Normalization (phonetic / edit-distance), Finding: Consistency falls as vocab grows (frequent variants become separate whole tokens) (+22 more)

### Community 9 - "demo.py"
Cohesion: 0.09
Nodes (40): best_model(), main(), Compare sentiment classifiers on the same split as run.py, for 3 classes and…, Best classifier found: word 1-2 grams and character 2-5 grams, linear SVM., The two tasks: all 3 classes, and positive vs negative only., split(), tasks(), build_best() (+32 more)

## Knowledge Gaps
- **18 isolated node(s):** `jupyter`, `Pak-Austria Fachhochschule: Institute of Applied Sciences and Technology`, `GitHub repo roman-urdu-subword-tokenizers`, `results/ directory (metrics.csv, variants.csv, downstream.csv, plots)`, `Abstract` (+13 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 74 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `plot()` connect `plot` to `Final Report: Benchmarking BPE vs WordPiece on Roman Urdu`, `run.py`?**
  _High betweenness centrality (0.175) - this node is a cross-community bridge._
- **Why does `load_data()` connect `demo.py` to `Final Report: Benchmarking BPE vs WordPiece on Roman Urdu`, `run.py`, `normalize.py`, `robustness.py`, `clean`?**
  _High betweenness centrality (0.155) - this node is a cross-community bridge._
- **Why does `intrinsic()` connect `run.py` to `Final Report: Benchmarking BPE vs WordPiece on Roman Urdu`, `plot`, `robustness.py`?**
  _High betweenness centrality (0.091) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `load_data()` (e.g. with `UCI Roman Urdu Data Set` and `pandas`) actually correct?**
  _`load_data()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `jupyter`, `Pak-Austria Fachhochschule: Institute of Applied Sciences and Technology`, `GitHub repo roman-urdu-subword-tokenizers` to the rest of the system?**
  _18 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Final Report: Benchmarking BPE vs WordPiece on Roman Urdu` be split into smaller, more focused modules?**
  _Cohesion score 0.08602150537634409 - nodes in this community are weakly interconnected._
- **Should `run.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10541310541310542 - nodes in this community are weakly interconnected._