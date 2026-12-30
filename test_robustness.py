"""Small sanity checks for robustness.py. Run: python test_robustness.py"""
import random
import re

from classifiers import split
from robustness import ALTERNATIVES, ATTESTED, SOURCES, bootstrap, by_rule, flips, respell
from run import VARIANTS, load_data

text = "yeh film bohat achi hai lekin mujhe kahani pasand nahi aayi 10 don't good"

for source in SOURCES:
    a, b = (respell(text, random.Random(1), 0.5, source) for _ in range(2))
    assert a == b  # same seed, same result
    assert respell(text, random.Random(1), 0, source) == text
    full = respell(text, random.Random(1), 1, source)
    assert full != text
    assert len(full.split()) == len(text.split())
    assert full.endswith("10 don't good") and " film " in full  # English and numbers untouched

for word in ["bohat", "nahi", "hai", "acha"]:
    new = respell(word, random.Random(0), 1)
    assert new != word and new in ALTERNATIVES[word], (word, new)
assert respell("kia", random.Random(0), 1) == "kia"  # ambiguous: what / did
assert "krna" in by_rule("karna")
assert "krna" not in by_rule("karna", common={"krna"})
assert by_rule("hai") == by_rule("cricket") == []

assert flips(["a", "b", "a", "b"], ["a", "a", "a", "b"]).mean() == 0.25
assert list(bootstrap(flips(["a"] * 9, ["a"] * 9))) == [0, 0]

# Every attested spelling really occurs in the train part, which is what the table was made from.
train_words = set(re.findall(r"[a-z]+", " ".join(split(load_data())[0]["text"])))
spellings = {w for group in ATTESTED for w in group}
assert spellings <= train_words, spellings - train_words
missing = {w for ws in VARIANTS.values() for w in ws} & train_words - spellings
assert missing <= {"pakistan"}, missing  # its other spellings are not in the data

print("all checks passed")
