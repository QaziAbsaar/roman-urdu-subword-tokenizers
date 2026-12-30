"""Negation handling: mark the words a negator applies to, so "acha nahi" stops counting as "acha".

Usage: python negation.py   (compares with best_model, writes results/negation.csv)
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from classifiers import best_model, split, tasks
from run import OUT, load_data

# nahi, nahin, nahein, nhi, nh, nai, ni, mat, ... ("na" is handled in negators; "ne", "nae" are usually not negation)
NEGATOR = re.compile(r"(?:na+h+[aeiy]*n*|nh+[aeiy]*n*|na+i+|ni+|mat|not|don'?t)$")
NA = {"na", "naa"}
TOKEN = re.compile(r"[a-z0-9_']+|[.,!?;:()\"]+")
# Urdu clauses end in the verb, so "hai"/"tha" closes a clause just like punctuation or "lekin" does.
COPULA = set("hai hain hay hy h he hein hn tha thi the thay thy thin hoon hun hon".split())
BOUNDARY = COPULA | set("lekin lakin magar mgr aur or kyunke kyunki kyonke balke phir but and".split())
# Words that carry no sentiment: skipped when looking for the negated word.
FILLER = set("ye yeh yh wo woh is us in un ko ka ki ke k kay se sy mein main mai me mn ne ny par pe py bhi b hi "
             "to tou mujhe koi kuch bohat bohot bahut boht buht bilkul itna itni itne ab ap aap hum tum".split())

# Written by us, not taken from the dataset, and before the method was designed. + is Positive, - is Negative.
# Even lines are the development half (used to choose the design), odd lines the final half (scored once).
CHALLENGE = {
    "negated positive": """
        - acha nahi tha
        - khana acha nahi hai
        - mujhe ye film pasand nahi ayi
        - ye mobile acha nhi hai
        - service achi nahin thi
        - main khush nahi hoon
        - quality behtar nahi hai
        - mujhe nahi pasand ye drama
        - koi faida nahi hua
        - ye log ache nai hain
        - maza nahi aya
        - ye theek nahi hai
        - drama bilkul acha nahi laga
        - is mein koi khoobi nahi
        - wo kamyab nahi hua
        - mausam khubsurat nahi tha
        - ye kaam sahi nahi kiya
        - itna acha gana nahi hai
        - team achi nahi kheli
        - ye jagah saaf nahi hai""",
    "negated negative": """
        + bura nahi hai
        + khana kharab nahi tha
        + ye film buri nahi thi
        + koi masla nahi hai
        + is mein koi kharabi nahi
        + mujhe koi shikayat nahi
        + wo jhoot nahi bolta
        + ab koi pareshani nahi hai
        + ye mobile bekar nahi hai
        + kaam mushkil nahi tha
        + dar nahi lagta ab
        + service buri nhi hai
        + wo kabhi dhoka nahi deta
        + koi nuqsan nahi hua""",
    "no negation": """
        + khana bohat acha tha
        - khana bohat bura tha
        + mujhe ye film pasand ayi
        - ye film bilkul bekar thi
        + service bohat achi hai
        - service bohat kharab hai
        + main bohat khush hoon
        - main bohat pareshan hoon
        + team ne zabardast khela
        - team ne bohat bura khela
        + ye jagah khubsurat hai
        - ye jagah gandi hai
        + maza aa gaya
        - mera waqt barbad hua""",
    "na particle": """
        + acha hai na
        - bura hai na
        + ye gana kitna pyara hai na
        - kitna ganda khana hai na
        + film achi thi na yaar
        - wo jhoota hai na
        + mausam khubsurat hai na
        - ye mobile bekar hai na
        + maza aya na
        - service kharab thi na
        - na acha hai na sasta
        - na khana acha tha na service""",
}


def is_word(token):
    return token[0].isalnum() or token[0] in "_'"


def negators(tokens):
    """Positions of the negators. "na" is only a tag ("acha hai na") at the end of a clause or after "hai"/"tha"."""
    found = []
    for i, token in enumerate(tokens):
        if token in NA:
            at_end = i + 1 == len(tokens) or not is_word(tokens[i + 1])
            after_copula = i > 0 and tokens[i - 1] in COPULA
            neither_nor = bool(NA & set(tokens[:i]))  # na acha hai na sasta
            if not at_end and (neither_nor or not after_copula):
                found.append(i)
        elif NEGATOR.match(token):
            found.append(i)
    return found


def mark(text):
    """Prefix not_ to the nearest content word on each side of a negator, within its clause."""
    matches = list(TOKEN.finditer(text))
    tokens = [m.group() for m in matches]
    marked = set()
    for i in negators(tokens):
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(tokens) and is_word(tokens[j]) and tokens[j] not in BOUNDARY:
                if tokens[j] not in FILLER | NA and not NEGATOR.match(tokens[j]):
                    marked.add(j)
                    break
                j += step
    for j in sorted(marked, reverse=True):
        start = matches[j].start()
        text = text[:start] + "not_" + text[start:]
    return text


def negation_model():
    """best_model with both the word and the character n-grams reading the marked text."""
    features = make_union(TfidfVectorizer(preprocessor=mark, ngram_range=(1, 2), sublinear_tf=True),
                          TfidfVectorizer(preprocessor=mark, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))
    return make_pipeline(features, LinearSVC(C=0.3))


def challenge(category, half):
    """Texts and labels of one half: 0 is development, 1 is final."""
    lines = [line.strip() for line in CHALLENGE[category].strip().splitlines()][half::2]
    return [line[2:] for line in lines], np.array(["Positive" if line[0] == "+" else "Negative" for line in lines])


def compare(models, texts, y):
    """Scores before and after, and how many predictions were fixed or broken."""
    before, after = (model.predict(texts) for model in models)
    row = {"n": len(y), "acc_before": 100 * accuracy_score(y, before), "acc_after": 100 * accuracy_score(y, after)}
    row["f1_before"], row["f1_after"] = (100 * f1_score(y, p, average="macro") for p in (before, after))
    return {**row, "fixed": sum((before != y) & (after == y)), "broken": sum((before == y) & (after != y))}


def main():
    rows = []
    for task, data in tasks(load_data()).items():
        train, test = split(data)
        models = [make().fit(train["text"], train["label"]) for make in (best_model, negation_model)]
        rows.append({"task": task, "data": "test", **compare(models, test["text"], test["label"].to_numpy())})
        negated = test[[bool(negators(TOKEN.findall(text))) for text in test["text"]]]
        rows.append({"task": task, "data": "test with negator",
                     **compare(models, negated["text"], negated["label"].to_numpy())})
        for half, name in enumerate(["dev", "final"]):
            parts = [challenge(category, half) for category in CHALLENGE]
            parts.append((sum((texts for texts, _ in parts), []), np.concatenate([y for _, y in parts])))
            for category, (texts, y) in zip([*CHALLENGE, "all"], parts):
                row = compare(models, texts, y)
                del row["f1_before"], row["f1_after"]  # single-class categories
                rows.append({"task": task, "data": f"challenge {name}: {category}", **row})
        print(task, "| acha nahi tha:", *[model.predict(["acha nahi tha"])[0] for model in models])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format="%.2f", na_rep=""))
    table.round(2).to_csv(OUT / "negation.csv", index=False)


if __name__ == "__main__":
    main()
