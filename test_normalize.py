"""Development list and checks for normalize.py. Run: python test_normalize.py

SAME and DIFFERENT were written by hand to choose the thresholds in normalize.py.
They share no word with VARIANTS in run.py, which is kept for the final test only.
"""
import itertools
import pickle
import tempfile
from collections import Counter
from pathlib import Path

from normalize import WORD, Normalizer, distance, ending, skeleton

# Spellings of one word: every pair inside a group should land on one canonical form.
SAME = [g.split() for g in """
mein mien mei
hain hein hen hn
kar kr ker
rahi rhi
raha rha
rahe rahy rahay
gaya gya gia
liye leye liay lye
diya dia deya
baat bat
sath saath
waqt waqat
chahiye chahye chahie
ziyada zyada ziada ziyadah
sahi sahe
kuch kch kuchh
bilkul bilkol
zaroor zarur zaror
khubsurat khoobsurat
koshish kosish
hukumat hakumat hukoomat
taleem talim
mushkil mushkl
dost doost
karna krna
karta krta
karti krti
karte krte krty karty
mohabbat muhabbat mohabat
zaban zuban
kamyabi kamiyabi
haqeeqat haqiqat
insan insaan
duniya dunya
lekin lakin
magar mager
pehle phele pehlay pehly
behtareen behtreen
izzat izat
khud khood
larki ladki
ameen aameen
hamesha hamaisha
pora poora pura
pori poori puri
abhi abi
kabhi kabi
phir phr pher
sirf srf
tareekh tarikh
intezar intizar
dobara dubara
ghalat galat
mulk mulak
thora thoda
koi koe
khayal khyal
afsos afsoos
hum ham hm
saal sal
wazir wazeer
unhon unho
logon logo
jahan jaha
yahan yaha
wahan waha
haan han ha
hun hoon hu
mai main
ye yeh
wo woh
na naa
ja jaa
se say sy sey
ne nay ny ney
ke kay ky
""".strip().splitlines()]

# Different words that look alike and must stay apart.
DIFFERENT = [tuple(p.split()) for p in """
kam kaam
mera meri
mera mere
karta karti
karta karte
raha rahi
raha rahe
hua hui
apna apni
apni apne
hota hoti
tha thi
ka ki
ka ke
ka ko
ki ko
se sa
ho hon
thi thin
log logon
din deen
din dain
dil dal
dil deal
kal kaal
sab sabr
ghar gar
bal bol
man main
men mein
jana jane
jata jati
khan khana
khan kahan
kahan kahani
kaha kahan
sadar sardar
nazar nazir
ali ala
ali alia
mil mile
mar maar
hal haal
shakhs shakhsiyat
umar umra
film filmon
team tum
time tum
same sam
the tha
beta better
best bas
beta beti
good god
game gum
hate hath
hot hota
car kar
sir sar
sir sirf
sun son
pora pori
bara bari
bacha bachi
tera teri
kare karo
dekha dekho
chala chalo
rakha rakhi
soch such
jeet jet
hero hira
nice nichay
love lo
are ara
road rad
role rol
hoti hotin
karo karon
gai gain
jaye jayen
chuki chukin
gai gaye
hue hui
yahan yahi
kis kisi
aur aurat
mard murad
bad bed
pani pine
sham sharam
ga gaya
ge gai
ta tha
le liye
de diye
la liya
shahid shaheed
kamal kamil
salam salim
qabil qabool
alam aalim
hakim hukam
malik mulk
akram ikram
bara baara
barish baras
jamal jamil
umeed ahmed
price prize
india indian
inho unho
idhar udhar
iss uss
in un
koi ki
hui hi
hua ha
ga gya
bara bura
bari buri
soch sach
log lag
dor dar
aya aa
azam azeem
kaam qaim
jan jin
bana bina
shadi shahid
""".strip().splitlines()]


def pairs(words):
    return list(itertools.combinations(words, 2))


def dev_quality(norm):
    """(merged, all) pairs of SAME and of DIFFERENT, counting only words seen in fit."""
    def check(candidates):
        seen = [p for p in candidates if p[0] in norm.map and p[1] in norm.map]
        return [(a, b) for a, b in seen if norm.word(a) == norm.word(b)], seen
    return check([p for g in SAME for p in pairs(g)]), check(DIFFERENT)


def heldout(norm):
    """VARIANTS from run.py: (merged pairs, pairs, word -> spelling) per group. Not for tuning."""
    from run import VARIANTS
    return {name: (sum(norm.word(a) == norm.word(b) for a, b in pairs(words)), len(pairs(words)),
                   {w: norm.word(w) for w in words}) for name, words in VARIANTS.items()}


def main():
    from classifiers import split
    from run import VARIANTS, load_data

    dev_words = {w for g in SAME + DIFFERENT for w in g}
    assert not dev_words & {w for g in VARIANTS.values() for w in g}, "development list overlaps the test set"

    # spelling distance and endings
    assert distance("karna", "krna", 1) < distance("karna", "kurna", 1) < distance("karna", "marna", 9)
    assert ending("karta") != ending("karti") != ending("karte")
    assert skeleton("khoobsurat") == skeleton("khubsurat")

    train, _ = split(load_data())
    norm = Normalizer()
    assert norm.fit(train["text"]) is norm

    # words: canonical forms are stable, unknown words stay, unseen spellings map
    groups = norm.groups()
    assert all(norm.word(c) == c and c not in v for c, v in groups.items())
    assert norm.word("xqzptk") == "xqzptk" and norm.word("") == ""
    assert "karnaaaaaa" not in norm.map and norm.word("karnaaaaaa") == norm.word("karna")

    # the most frequent spelling is the canonical one
    counts = Counter(w for t in train["text"] for w in WORD.findall(t))
    assert all(counts[c] >= counts[w] for c, v in groups.items() for w in v)

    # text: punctuation, digits and spacing intact, and a second pass changes nothing
    assert norm("krna,  rha!! 2nd don't 100% (krta)") == "karna,  raha!! 2nd don't 100% (karta)"
    assert norm("") == ""
    for t in train["text"].head(2000):
        once = norm(t)
        assert norm(once) == once
        assert WORD.sub("w", once) == WORD.sub("w", t)

    # save, load and pickle keep the behaviour, for unseen words too
    with tempfile.TemporaryDirectory() as d:
        norm.save(Path(d) / "norm.json")
        loaded = Normalizer.load(Path(d) / "norm.json")
    for copy in (loaded, pickle.loads(pickle.dumps(norm))):
        assert copy.groups() == groups
        assert copy.word("karnaaaaaa") == norm.word("karna")

    # small inputs, and the same input gives the same result
    small = train["text"].head(300)
    assert Normalizer().fit(small).map == Normalizer().fit(small).map
    assert Normalizer().fit(["salam dost"]).word("salam") == "salam"

    # quality on the development list
    (merged, same), (wrong, different) = dev_quality(norm)
    recall, false = len(merged) / len(same), len(wrong) / len(different)
    print(f"development recall {recall:.3f}, false merges {false:.3f}")
    assert recall >= 0.68 and false <= 0.09

    print("all checks passed")


if __name__ == "__main__":
    main()
