import json
import re
import sys

from opencc import OpenCC

ALLOWED_LATIN = {"GPU", "AI", "API", "CPU", "TPU", "CUDA", "NVIDIA", "ROI", "MLOps", "VENDOR"}
s2tw = OpenCC("s2tw")


def in_big5(char):
    try:
        char.encode("big5")
        return True
    except UnicodeEncodeError:
        return False


def simplified(text):
    """不在 Big5 字集、且 OpenCC 會轉成台灣正體的漢字；兩岸都用的字（台、里、干等）不計。"""
    cjk = [c for c in text if "一" <= c <= "鿿"]
    return [c for c in cjk if not in_big5(c) and s2tw.convert(c) != c], len(cjk)


def latin_words(text):
    return [w for w in re.findall(r"[A-Za-z]{3,}", text) if w not in ALLOWED_LATIN]


def texts(data):
    if "replies" in data:
        return [r["text"] for r in data["replies"]]
    return [r["text"] for r in data["single"]["zh"]["runs"]]


for path in sys.argv[1:]:
    data = json.load(open(path, encoding="utf-8"))
    rows = [simplified(t) for t in texts(data)]
    if "replies" in data:
        leaked = sum(1 for bad, _ in rows if bad)
        per10k = sum(len(bad) for bad, _ in rows) / sum(n for _, n in rows) * 10000
        print(f"{data['label']}: {leaked}/{len(rows)} replies with simplified characters, {per10k:.2f} per 10,000 CJK")
    else:
        for i, ((bad, total), text) in enumerate(zip(rows, texts(data)), 1):
            print(f"{data['label']} run{i}: {len(bad)} simplified of {total} CJK chars {''.join(sorted(set(bad)))}; latin: {latin_words(text)}")
