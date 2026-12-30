"""Interactive demo: label many Roman Urdu comments at once, or see how each tokenizer cuts one sentence.

Usage: python demo.py   (run python run.py and python robustness.py first), then open
http://localhost:8000, or http://localhost:8000/?sample=1 to start with sample comments.
"""
import json
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from classifiers import best_model, split, tasks
from normalize import WORD, Normalizer
from run import OUT, SEED, VOCAB_SIZES, clean, load_data

PAGE = Path(__file__).with_name("demo.html").read_bytes()
NAMES = [f"{algo}_{size}" for algo in ["bpe", "wordpiece"] for size in VOCAB_SIZES]
LABELS = ["Positive", "Neutral", "Negative"]
SYSTEM = "normalizer + best_model"  # its row in results/robustness.csv
MAX_COMMENTS = 2000
MAX_CHARS = 500
MAX_BODY = 6_100_000  # bytes; more than the page can send within the two limits above

# The samples are the first N_SAMPLES of the shuffled 3-class test split, minus these positions. They were
# chosen from the text alone: 24 names a private person, 30 is abusive, 31 names a reporter.
N_SAMPLES = 30
SKIP_SAMPLES = [24, 30, 31]


def identity(tokens):
    return tokens


def build_models(df):
    """Load the saved tokenizers and train one sentiment classifier per tokenizer (same split as run.py)."""
    train, _ = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    texts = train["text"].tolist()
    models = {}
    for name in NAMES:
        tok = Tokenizer.from_file(str(OUT / "tokenizers" / f"{name}.json"))
        vec = TfidfVectorizer(analyzer=identity)
        X = vec.fit_transform([e.tokens for e in tok.encode_batch(texts)])
        with threadpool_limits(1):  # about 8 times faster here than with many threads
            clf = LogisticRegression(max_iter=1000).fit(X, train["label"])
        models[name] = (tok, vec, clf)
        print(f"ready {name}")
    return models


def fit_best(data):
    train, _ = split(data)
    norm = Normalizer().fit(train["text"].tolist())
    return norm, best_model().fit([norm(t) for t in train["text"]], train["label"])


def build_best(df):
    """Train the spelling fixer and the best classifier for both tasks; accuracy comes from robustness.csv."""
    scores = pd.read_csv(OUT / "robustness.csv")
    scores = scores[scores["system"] == SYSTEM].groupby("task")["clean_accuracy"].first()
    data = tasks(df)
    fitted = Parallel(n_jobs=len(data))(delayed(fit_best)(d) for d in data.values())
    print("ready best model for both tasks")
    return {task: (norm, model, float(scores[task])) for task, (norm, model) in zip(data, fitted)}


def pick_samples(df):
    """Sample comments with their dataset labels, from comments the 3-class model was not trained on."""
    _, test = split(df)
    test = test.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return test.drop(SKIP_SAMPLES).head(N_SAMPLES)


def fix_spelling(norm, text):
    """The fixed text in parts: [text, original spelling], or [text, None] where nothing changed."""
    parts, end = [], 0
    for m in WORD.finditer(text):
        fixed = norm.word(m[0])
        if fixed != m[0]:
            parts += [[text[end:m.start()], None], [fixed, m[0]]]
            end = m.end()
    parts.append([text[end:], None])
    return [p for p in parts if p[0]]


def label_all(system, texts):
    """One {label, fixed} per comment. The label is None when no Roman letters are left after cleaning."""
    norm, model, _ = system
    rows = [{"label": None, "fixed": fix_spelling(norm, clean(t))} for t in texts]
    readable = [r for r in rows if any(re.search("[a-z]", part) for part, _ in r["fixed"])]
    if readable:
        labels = model.predict(["".join(part for part, _ in r["fixed"]) for r in readable])
        for row, label in zip(readable, labels):
            row["label"] = str(label)
    return rows


def analyze_batch(best, comments, dataset_labels=None):
    """Label every comment and add up the labels. Percentages are of the comments that got a label."""
    rows = label_all(best["3-class"], comments)
    counts = Counter(r["label"] for r in rows)
    labelled = len(rows) - counts[None]
    data = {"accuracy": best["3-class"][2], "total": len(rows), "labelled": labelled,
            "summary": [{"label": l, "count": counts[l],
                         "percent": round(100 * counts[l] / labelled, 1) if labelled else 0} for l in LABELS],
            "rows": [{"text": t, **r} for t, r in zip(comments, rows)]}
    if dataset_labels is not None:
        for row, label in zip(data["rows"], dataset_labels):
            row["dataset_label"] = label
        data["matches"] = sum(r["label"] == r["dataset_label"] for r in data["rows"])
    return data


def analyze(models, best, text):
    verdicts = {}
    for task, system in best.items():
        verdict = label_all(system, [text])[0]
        if verdict["label"]:
            verdicts[task] = {**verdict, "accuracy": system[2]}
    text = clean(text)  # the tokenizer rows were trained on text without the spelling fixer
    results = []
    for name, (tok, vec, clf) in models.items():
        enc = tok.encode(text)
        words = {}
        for token, word_id in zip(enc.tokens, enc.word_ids):
            words.setdefault(word_id, []).append(token)
        probs = clf.predict_proba(vec.transform([enc.tokens]))[0]
        algo, size = name.split("_")
        results.append({
            "algorithm": "BPE" if algo == "bpe" else "WordPiece",
            "vocab_size": int(size),
            "words": list(words.values()),
            "pieces": len(enc.tokens),
            "sentiment": {label: round(float(p), 3) for label, p in zip(clf.classes_, probs)},
        })
    return {"text": text, "n_words": len(results[0]["words"]) if text else 0,
            "verdicts": verdicts, "results": results}


def check_comments(comments):
    """Raise ValueError, with a message for the user, unless this is a list of comments within the limits."""
    if not isinstance(comments, list) or not all(isinstance(c, str) for c in comments):
        raise ValueError("Expected a list of comments.")
    if not comments:
        raise ValueError("There are no comments to label.")
    if len(comments) > MAX_COMMENTS:
        raise ValueError(f"Too many comments: {len(comments)}. The limit is {MAX_COMMENTS}.")
    for i, c in enumerate(comments, 1):
        if len(c) > MAX_CHARS:
            raise ValueError(f"Comment {i} is too long: {len(c)} characters. The limit is {MAX_CHARS}.")
    return comments


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # seconds to wait for a request that never finishes

    def do_GET(self):
        if self.path == "/api/sample":
            samples = self.server.samples
            return self.reply_json(analyze_batch(self.server.best, samples["text"].tolist(),
                                                 samples["label"].tolist()))
        self.reply(200, "text/html; charset=utf-8", PAGE)

    def do_POST(self):
        if self.path not in ("/api", "/api/batch"):
            return self.reply(404, "text/plain", b"not found")
        try:
            data = self.read_json()
            if self.path == "/api/batch":
                result = analyze_batch(self.server.best, check_comments(data.get("comments")))
            else:
                text = check_comments([data.get("text", "")])[0]
                result = analyze(self.server.models, self.server.best, text)
        except ValueError as e:
            return self.reply(400, "text/plain; charset=utf-8", str(e).encode())
        self.reply_json(result)

    def read_json(self):
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch("[0-9]{1,15}", length):
            raise ValueError("Missing or bad Content-Length.")
        if int(length) > MAX_BODY:
            raise ValueError(f"The request is too large. The limit is {MAX_BODY} bytes.")
        try:
            data = json.loads(self.rfile.read(int(length)))
        except (ValueError, RecursionError):
            raise ValueError("The request is not valid JSON.")
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")
        return data

    def reply_json(self, data):
        self.reply(200, "application/json", json.dumps(data).encode())

    def reply(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    df = load_data()
    server.models = build_models(df)
    server.best = build_best(df)
    server.samples = pick_samples(df)
    print("Demo running at http://localhost:8000  (Ctrl+C to stop)")
    server.serve_forever()
