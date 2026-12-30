"""Small sanity checks for demo.py. Run: python test_demo.py   (needs results/, see demo.py)"""
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import demo
from classifiers import split, tasks
from run import clean, load_data

df = load_data()
server = ThreadingHTTPServer(("127.0.0.1", 0), demo.Handler)
server.models = demo.build_models(df)
server.best = demo.build_best(df)
server.samples = demo.pick_samples(df)
threading.Thread(target=server.serve_forever, daemon=True).start()


def request(method, path, body=None, headers={}):
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=30)
    conn.request(method, path, body, headers)
    res = conn.getresponse()
    return res.status, res.read().decode()


def batch(comments):
    status, body = request("POST", "/api/batch", json.dumps({"comments": comments}))
    assert status == 200, body
    return json.loads(body)


# One result per comment, in order. Comments with nothing to read get no label and are not counted.
html = "<script>alert(1)</script> bohot acha"
comments = ["Bohot ACHA kapra hai", "", "   ", "bura service", "\U0001F600", "123", html]
data = batch(comments)
assert [r["text"] for r in data["rows"]] == comments  # HTML comes back as plain data
assert [r["label"] is None for r in data["rows"]] == [False, True, True, False, True, True, False]
assert (data["total"], data["labelled"]) == (7, 3)
assert sum(s["count"] for s in data["summary"]) == 3
assert abs(sum(s["percent"] for s in data["summary"]) - 100) < 0.2
assert batch([""])["labelled"] == 0

# The parts join up to exactly the text the model was given, and name the original spellings.
norm = server.best["3-class"][0]
for row in data["rows"]:
    assert "".join(new for new, _ in row["fixed"]) == norm(clean(row["text"]))
    assert "".join(was or new for new, was in row["fixed"]) == clean(row["text"])
assert any(was for _, was in data["rows"][0]["fixed"])

# The accuracy shown on the page is the accuracy of the models served.
for task, part in tasks(df).items():
    _, test = split(part)
    predicted = [r["label"] for r in demo.label_all(server.best[task], test["text"])]
    accuracy = 100 * (test["label"] == predicted).mean()
    assert abs(accuracy - server.best[task][2]) < 0.5, (task, accuracy)

status, body = request("GET", "/api/sample")
sample = json.loads(body)
assert status == 200 and sample["total"] == demo.N_SAMPLES
assert sample["matches"] == sum(r["label"] == r["dataset_label"] for r in sample["rows"])
assert not {r["text"] for r in sample["rows"]} & set(split(df)[0]["text"])  # none from the train part

# One sentence
status, body = request("POST", "/api", json.dumps({"text": "Yaar bohot achi movie"}))
one = json.loads(body)
assert status == 200 and set(one["verdicts"]) == {"3-class", "2-class"} and len(one["results"]) == len(demo.NAMES)
assert one["text"] == "yaar bohot achi movie"  # the tokenizers get the text without the fixer
assert request("POST", "/api", '{"text": ""}')[0] == 200

# Limits
assert batch(["a" * demo.MAX_CHARS] + ["acha"] * (demo.MAX_COMMENTS - 1))["total"] == demo.MAX_COMMENTS
bad = ["", "{", "[]", "null", "[" * 100_000, b"\xff", "{}", '{"comments": "acha"}', '{"comments": [1]}',
       '{"comments": []}', json.dumps({"comments": ["a" * (demo.MAX_CHARS + 1)]}),
       json.dumps({"comments": ["a"] * (demo.MAX_COMMENTS + 1)})]
for body in bad:
    assert request("POST", "/api/batch", body)[0] == 400, body[:50]
for body in ["{", '{"text": 5}', json.dumps({"text": "a" * (demo.MAX_CHARS + 1)})]:
    assert request("POST", "/api", body)[0] == 400, body[:50]
for length in [demo.MAX_BODY + 1, -1, "x"]:
    assert request("POST", "/api/batch", "{}", {"Content-Length": str(length)})[0] == 400, length

server.shutdown()
print("all checks passed")
