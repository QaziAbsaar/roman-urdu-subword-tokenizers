"""Small sanity checks for negation.py. Run: python test_negation.py"""
import pickle

from classifiers import split, tasks
from negation import mark, negation_model
from run import load_data

# negator after and before the word, and other spellings
assert mark("acha nahi tha") == "not_acha nahi tha"
assert mark("mujhe nahi pasand") == "mujhe nahi not_pasand"
assert mark("pasand nahi aya") == "not_pasand nahi not_aya"
for negator in ["nahin", "nhi", "nai", "nahein", "ni"]:
    assert mark(f"acha {negator} tha") == f"not_acha {negator} tha"

# unchanged without negation, including spacing and punctuation
for text in ["", "acha hai", "khana  acha tha, bohat!", "naya mobile acha hai", "us ne acha khela"]:
    assert mark(text) == text

# scope stops at punctuation, conjunctions and the verb of the previous clause
assert mark("acha hai, nahi") == "acha hai, nahi"
assert mark("film achi thi lekin maza nahi aya") == "film achi thi lekin not_maza nahi not_aya"
assert mark("gana acha hai awaz nahi") == "gana acha hai not_awaz nahi"
assert mark("nahi. acha hai") == "nahi. acha hai"

# "na" as a tag and as a negator
assert mark("acha hai na") == "acha hai na"
assert mark("maza aya na, bohat") == "maza aya na, bohat"
assert mark("tension na lein") == "not_tension na not_lein"
assert mark("na acha hai na sasta") == "na not_acha hai na not_sasta"

# the model survives pickling and learns the example this file exists for
train, _ = split(tasks(load_data())["2-class"])
model = pickle.loads(pickle.dumps(negation_model().fit(train["text"], train["label"])))
assert list(model.predict(["acha nahi tha", "acha tha"])) == ["Negative", "Positive"]

print("all checks passed")
