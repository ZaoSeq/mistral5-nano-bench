import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("BASE", "http://127.0.0.1:8080")
EFFORT = os.environ.get("EFFORT", "low")
PARALLEL = int(os.environ.get("PARALLEL", "8"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
TEMPLATE = "以下是單選題，請選出正確答案。\n\n{question}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n\n請在最後一行只寫「答案：」加上選項字母。"


def pick(text):
    """取「答案：X」的最後一個；沒有時取最後一個單獨出現的 A–D。"""
    found = re.findall(r"答案\s*[:：]\s*\**\s*([ABCD])", text)
    if found:
        return found[-1]
    found = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", text)
    return found[-1] if found else None


def ask(item):
    body = {
        "model": os.environ.get("MODEL", "default"),
        "messages": [{"role": "user", "content": TEMPLATE.format(**item)}],
        "temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "reasoning_effort": EFFORT,
        "chat_template_kwargs": {"reasoning_effort": EFFORT},
        "max_tokens": MAX_TOKENS,
    }
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    data = json.load(urllib.request.urlopen(req, timeout=1800))
    choice = data["choices"][0]
    text = choice["message"].get("content") or ""
    guess = pick(text)
    return {"subject": item["subject"], "index": item["index"], "answer": item["answer"], "guess": guess,
            "correct": guess == item["answer"], "text": text, "finish": choice["finish_reason"],
            "completion_tokens": data["usage"]["completion_tokens"], "seconds": round(time.time() - t, 2)}


def main(label, path):
    items = json.load(open(path, encoding="utf-8"))
    t = time.time()
    with ThreadPoolExecutor(PARALLEL) as pool:
        rows = list(pool.map(ask, items))
    wall = time.time() - t
    correct = sum(r["correct"] for r in rows)
    out = {"label": label, "settings": {"parallel": PARALLEL, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005,
           "reasoning_effort": EFFORT, "max_tokens": MAX_TOKENS, "template": TEMPLATE},
           "questions": len(rows), "correct": correct, "accuracy_pct": round(correct / len(rows) * 100, 1),
           "unparsed": sum(r["guess"] is None for r in rows), "wall_s": round(wall, 1),
           "completion_tokens": sum(r["completion_tokens"] for r in rows), "rows": rows}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/{label}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(label, f"{correct}/{len(rows)} = {out['accuracy_pct']}%, unparsed {out['unparsed']}, {out['wall_s']} s, {out['completion_tokens']} tokens", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
