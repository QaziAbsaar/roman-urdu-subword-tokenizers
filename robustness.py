"""Does a sentiment model give the same answer when a comment is spelled differently?

Usage: python robustness.py   (a few minutes)
Respells the test comments, compares the predictions before and after, with and without the
spelling fixer (normalize.py) and the negation model (negation.py), and writes
results/robustness.csv, results/robustness_tokenizers.csv and results/robustness.png.
"""
import importlib
import random
import re
from itertools import combinations, product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.metrics import accuracy_score, f1_score

from classifiers import best_model, split, tasks
from run import OUT, SEED, VARIANTS, intrinsic, load_data, train_tokenizer, variant_consistency

RATES = [0.25, 0.5, 1.0]
SEEDS = [0, 1, 2]
SOURCES = ["attested", "rules"]
BASE = "best_model"

# ---------------- respelling ----------------
# Compiled by hand from the TRAIN texts, without looking at normalize.py. One group per line, same
# word and same grammar (karte and karta are different words). A spelling listed in two groups
# (kia = what / did) is ambiguous: it can be the result of a respelling but is never changed itself.
ATTESTED = [group.split() for group in """
kya kia
kiya kia keya
nahi nahin nai nhi nahe nhe nahein nahee
hai hay hy
hain hein hyn hn
mein mien mn
acha achha accha achaa
achi achee achchi
ache achay achy
bohat bahut bohot boht bhot bahot buhat buht bht
mujhe mujhay mjhe mujhy mjhy mujy muje mje
kyun kyon kiun kion kyoon
yaar yar yaarr yarr yr yrr
theek thik theak thek thk
bhai bhae bhaee bhaii
zindagi zindgi zindagee zindage
khush khus kush
allah alla allha allaha
shukriya shukria shukrya
aur aor
kar kr ker
sath saath sth
hota hta
hoti hti
hote hoty hotay hotey
karna krna kerna
karne krne karnay karny krny kerne krnay
karta krta kerta
karti krti kerti
karte krte karty krty kartay kerte
karo kro
raha rha
rahi rhi
rahe rahay rahy rahey rhe rhy
gaya gya gia geya
gaye gae gaey gye
gayi gai gyi
diya dia deya dya dea
diye deye
liya lia leya lya
liye leye lye liay liy
phir phr pher
apne apny apnay apney
mera mra
meri mri
mere mery meray merey
tere tery
hum hm
tum tm
wo woh vo
ye yeh yh
tha thaa
bhi bhee bhe
koi koe
kuch kch khuch
sirf srf
lekin lakin laken lkn
pehla phela
pehli pheli
pehle pehlay pehly pehley phele phly pahle
agar agr ager
magar mgr magr
abhi abi
kabhi kabi kbhi kbi
jab jb
sab sb
tak tk
wale walay waly waley
sakta skta
sakti skti
sakte sakty saktay skte skty
laga lga
lagta lgta
lagti lgti
bilkul blkl blkul
jate jaty jatay
aisa esa aesa aysa
aisi esi aesi
aise ese aese aisy aisay
jaisa jesa
jaisi jesi
jaise jese jaisay jesy
kaisa kesa
kaise kese kaisay kesy
waise wese waisay wesy
waqt waqat
taraf trf tarf
tarah tarha trha
insan insaan
khilaf khilaaf khelaf
ziyada ziada zyada zayada ziyadah
kamyab kamiyab kamyaab
kamyabi kamiyabi
awam awaam
afrad afraad
khayal khyal
duniya dunya dunia
aaj aj ajj
ameen aameen
wazir wazeer
wajah waja
jagah jaga jga
naam nam
baat bt
baad bd
saal sal
yaad yad
aap ap
apka aapka
apki aapki
apko aapko
apke apky aapke
chahiye chahye chaheye chahy chaiye
hamara hmara humara
hamari hmari humari
hamare hamary hamaray hmary humare
tumhari tmhari
dekho daikho
dosra dusra doosra
dosri dusri doosri
dosre dosray dosry dusray
yahan yehan yahn
samne samnay samny saamne
mashallah mashaallah
inshallah inshaallah
hissa hisa
bache bachay bachy
maza mza
tareekh tarikh tarekh
shuru shuro
halat halaat
kafi kaafi
baqi baki baaki
khatam khtm
pata pta
qaum quom qoum qaom
sahi sahee sahe
galat ghalat
pyar piyar pyaar
khubsurat khobsurat khoobsurat
behtareen behtreen
ghatia ghatiya ghatya
lanat laanat lannat
mohabbat muhabbat mohabat
kon kaun
nazar nazr nzr
""".strip().splitlines()]

# Frequent English words in the train texts, never respelled (on top of scikit-learn's stop words).
ENGLISH = ENGLISH_STOP_WORDS | set("""
team film films drama dramas police good great nice best love like time thanks thank thnx please sorry
school college university uncle aunty squash cricket football hockey league match matches test open world
class video videos party vote band quality final career general special post acting america american india
indian british england english firing award awards product judge court minister runs photo phone mobile news
size price record august january february march april june july september october november december order
hospital international national army chief role road page song songs play player players game games series
release captain director actor actress episode number media govt government assembly support life market
just check work super leader company result performance level foundation case major interview start change
president send mean make made look looking think really real very well right wrong true free paper photo
pakistan title white black blue green colour color colours story shows show music sweet beautiful cute
happy love lovely perfect amazing awesome excellent worst poor nice baby girl girls boys women people
peoples life live office service center committee academy business doctor teacher student students
science education exam paper book books read write download upload facebook youtube google internet
computer camera screen picture pictures style fashion dress skin cream face hair diet food rice drink
coca cola water health fitness energy light power gift card cards ticket hotel travel tour airport train
road house home family mother father brother sister wife husband friend friends lady king queen state
country city north south east west center street bank dollar dollars money sale discount cheap order
delivery received receive parcel seller original fake product products item items waste worse
shirt shirts tight type area code size small large medium comment comments like share admin group page
join follow message call number contact online website link site apply form training upgrade employees
board member secretary security commission congress senate election conference report council
speech speed power bomb fire action hero star stars villain singer comedy movie movies cinema scene stage
studio channel channels programme program serial stadium champion wicket wickets over overs bowler
batsman ball balls score target tournament trophy coach captain club grand prix master junior senior
super prime supreme royal double single first second third week month year years days today tomorrow
night morning birthday welcome hello wish wishes luck hope enjoy enjoyed feel feeling want need know
love come back take give help keep said says tell told talk stop wait watch year sure thing things
nothing everything something always never ever also much many more most some only same other another
long short high higher fast slow hard easy early late last next near clean clear simple different
important public private social political human rights bill honey wise fair able idea issue point reply
channel google robot photos hollywood bollywood steven jolie""".split())
NOT_URDU = re.compile(r"(tion|sion|ing|ment|ness|ity|ture)s?$|ck|x|^(ha){2,}h*$")  # or laughter

# General habits, as (pattern, replacement). Rules never touch a final -a or -i, which carry gender.
RULES = [(re.compile(pattern), new) for pattern, new in [
    # karna -> krna, bacha -> bcha, but not before h or a doubled letter (lahore, hissa)
    (r"(?<=[^aeiouy])[aiu](?=([^aeiouyh])(?!\1)[^aeiouy]*[aeiouy])", ""),
    (r"aa", "a"),                                        # kaam -> kam
    (r"ee", "i"), (r"oo", "u"),                          # tareekh -> tarikh, khoob -> khub
    (r"(?<=[^aeiouy])e$", "ay"),                         # karne -> karnay
    (r"(?<=[^aeiouy])e$", "y"),                          # karne -> karny
    (r"(?<=[^aeiouy])ay$", "e"),                         # walay -> wale
    (r"([^aeiou])\1", r"\1"),                            # mohabbat -> mohabat
    (r"iya", "ia"), (r"ia(?=.)", "iya"),                 # duniya -> dunia
    (r"(?<=[^aeiouy])ai(?=[^aeiouy])", "e"),             # kaise -> kese
    (r"(?<=[^aeiouy])au(?=[^aeiouy])", "o"),             # daur -> dor
    (r"q", "k"), (r"^ph", "f"),                          # qabool -> kabool, phir -> fir
]]


def alternatives():
    """{spelling: other attested spellings}, without English or ambiguous spellings as keys."""
    spellings = [w for group in ATTESTED for w in group]
    return {w: [v for v in group if v != w] for group in ATTESTED for w in group
            if w not in ENGLISH and spellings.count(w) == 1}


ALTERNATIVES = alternatives()


def by_rule(word, common=frozenset()):
    """All spellings one rule away. Results in `common` are dropped: they may be another word."""
    if len(word) < 4 or word in ENGLISH or NOT_URDU.search(word):
        return []
    results = {pattern.sub(new, word, count=1) for pattern, new in RULES}
    return sorted(w for w in results - {word} if len(w) > 2 and w not in common and w not in ENGLISH)


def respell(text, rng, rate, source="attested", common=frozenset()):
    """Respell each word that has another spelling with probability `rate`."""
    def change(match):
        word = match.group()
        options = ALTERNATIVES.get(word, []) if source == "attested" else by_rule(word, common)
        # Draw even at rate 0, so that a higher rate changes a superset of the same words.
        draw, pick = rng.random(), rng.random()
        return options[int(pick * len(options))] if options and draw < rate else word
    # Only whole words made of letters: 10th, don't and user_name do not match.
    return re.sub(r"(?<![\w'])[a-z]+(?![\w'])", change, text)


def respell_all(texts, seed, rate, source, common):
    rng = random.Random(seed)
    return [respell(t, rng, rate, source, common) for t in texts]


def common_words(texts, min_count=5):
    """Words seen at least min_count times."""
    vec = CountVectorizer(token_pattern=r"[a-z]+")
    counts = np.asarray(vec.fit_transform(texts).sum(axis=0)).ravel()
    return frozenset(w for w, i in vec.vocabulary_.items() if counts[i] >= min_count)


# ---------------- metrics ----------------
def flips(before, after):
    """1 for each comment whose prediction changed, else 0. The mean is the flip rate."""
    return (np.asarray(before) != np.asarray(after)).astype(float)


def bootstrap(diff, n=2000):
    """95% interval of the mean of per-comment differences, resampling comments (paired)."""
    idx = np.random.default_rng(SEED).integers(0, len(diff), (n, len(diff)))
    return np.percentile(100 * diff[idx].mean(axis=1), [2.5, 97.5])


def predict_all(make_model, norm, train, texts, respelled):
    """Fit once; predictions for the clean comments and for every respelled version of them."""
    prepare = (lambda ts: [norm(t) for t in ts]) if norm else list
    model = make_model().fit(prepare(train["text"]), train["label"])
    return model.predict(prepare(texts)), {k: model.predict(prepare(ts)) for k, ts in respelled.items()}


def evaluate(df, systems, make_norm):
    """One row per task, system, source and rate. systems: {name: (make_model, use the fixer?)}."""
    rows = []
    for task, data in tasks(df).items():
        train, test = split(data)
        gold, texts = test["label"].to_numpy(), test["text"].tolist()
        common = common_words(train["text"])
        respelled = {(src, rate, seed): respell_all(texts, seed, rate, src, common)
                     for src in SOURCES for rate in RATES for seed in SEEDS}
        norm = make_norm().fit(train["text"].tolist()) if make_norm else None
        outputs = Parallel(n_jobs=len(systems))(
            delayed(predict_all)(make_model, norm if fixed else None, train, texts, respelled)
            for make_model, fixed in systems.values())
        outputs = dict(zip(systems, outputs))
        # Per comment: was the clean prediction right, and how often did it flip over the seeds.
        right = {name: (clean == gold).astype(float) for name, (clean, _) in outputs.items()}
        for name, (clean, after) in outputs.items():
            d_clean = right[name] - right[BASE]
            clean_low, clean_high = bootstrap(d_clean)
            for src, rate in product(SOURCES, RATES):
                def flip_table(system):  # seeds x comments
                    before, preds = outputs[system]
                    return np.array([flips(before, preds[src, rate, seed]) for seed in SEEDS])
                flip = flip_table(name)
                d_flip = (flip - flip_table(BASE)).mean(axis=0)
                flip_low, flip_high = bootstrap(d_flip)
                accs = [100 * accuracy_score(gold, after[src, rate, seed]) for seed in SEEDS]
                versions = [respelled[src, rate, seed] for seed in SEEDS]
                rows.append({
                    "task": task, "system": name, "source": src, "rate": rate,
                    "clean_accuracy": 100 * right[name].mean(),
                    "clean_macro_f1": 100 * f1_score(gold, clean, average="macro"),
                    "respelled_accuracy": np.mean(accs), "respelled_accuracy_sd": np.std(accs, ddof=1),
                    "flip_rate": 100 * flip.mean(),
                    "flip_rate_sd": 100 * flip.mean(axis=1).std(ddof=1),
                    "flip_diff": 100 * d_flip.mean(),
                    "flip_diff_low": flip_low, "flip_diff_high": flip_high,
                    "clean_diff": 100 * d_clean.mean(),
                    "clean_diff_low": clean_low, "clean_diff_high": clean_high,
                    "words_changed": 100 * np.mean([words_changed(texts, v) for v in versions]),
                    "comments_changed": 100 * np.mean([flips(texts, v).mean() for v in versions]),
                })
        print(f"done {task}")
    return pd.DataFrame(rows)


def words_changed(before, after):
    pairs = [(a, b) for x, y in zip(before, after) for a, b in zip(x.split(), y.split())]
    return sum(a != b for a, b in pairs) / len(pairs)


def compare_tokenizers(df, make_norm, size=4000):
    """BPE and WordPiece trained on raw and on normalized train texts."""
    train, test = (part["text"].tolist() for part in split(df))
    versions = {"raw": (train, test, VARIANTS)}
    if make_norm:
        norm = make_norm().fit(train)
        versions["normalized"] = ([norm(t) for t in train], [norm(t) for t in test],
                                  {k: [norm.word(w) for w in ws] for k, ws in VARIANTS.items()})
    rows = []
    for name, (tr, te, variants) in versions.items():
        # Caveat: two variants that become the same string have consistency 1.0 by definition. That
        # says nothing about the tokenizer. The real quantity is how many variants map together,
        # which is variant_pairs_merged.
        pairs = [a == b for ws in variants.values() for a, b in combinations(ws, 2)]
        for algo in ["BPE", "WordPiece"]:
            tok = train_tokenizer(algo, size, tr)
            rows.append({
                "algorithm": algo, "vocab_size": size, "train_text": name,
                "fertility": intrinsic(tok, te)["fertility"],
                "distinct_words": len({w for t in tr for w in re.findall(r"[a-z]+", t)}),
                "variant_consistency": np.mean([variant_consistency(tok, ws) for ws in variants.values()]),
                "variant_pairs_merged": 100 * np.mean(pairs)})
    return pd.DataFrame(rows)


def plot(df, path):
    """Flip rate against respelling rate; error bars are the spread over seeds."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for row, task in zip(axes, df["task"].unique()):
        for ax, src in zip(row, SOURCES):
            part = df[(df["task"] == task) & (df["source"] == src)]
            for name, g in part.groupby("system", sort=False):
                ax.errorbar(100 * g["rate"], g["flip_rate"], yerr=g["flip_rate_sd"],
                            marker="o", capsize=3, label=name)
            ax.set_title(f"{task}, {src} respellings")
            ax.grid(alpha=0.3)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Respellable words that were respelled (%)")
    fig.supylabel("Comments whose predicted label changed (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def optional(module, name):
    """module.name, or None with a message when the module does not exist."""
    try:
        return getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as e:
        if e.name != module:
            raise
        print(f"{module}.py not found: skipping the systems that need it")


def run(make_norm, make_negation, out=OUT):
    out = Path(out)
    out.mkdir(exist_ok=True)
    systems = {BASE: (best_model, False)}
    if make_norm:
        systems["normalizer + best_model"] = (best_model, True)
    if make_negation:
        systems["negation_model"] = (make_negation, False)
    if make_norm and make_negation:
        systems["normalizer + negation_model"] = (make_negation, True)

    df = load_data()
    results, tokenizers = evaluate(df, systems, make_norm), compare_tokenizers(df, make_norm)
    results.round(2).to_csv(out / "robustness.csv", index=False)
    tokenizers.round(3).to_csv(out / "robustness_tokenizers.csv", index=False)
    plot(results, out / "robustness.png")
    shown = ["task", "system", "source", "rate", "clean_accuracy", "clean_macro_f1",
             "respelled_accuracy", "flip_rate", "flip_rate_sd", "flip_diff", "flip_diff_low", "flip_diff_high"]
    print(results[shown].round(2).to_string(index=False))
    print(tokenizers.round(3).to_string(index=False))


def main():
    run(optional("normalize", "Normalizer"), optional("negation", "negation_model"))


if __name__ == "__main__":
    main()
