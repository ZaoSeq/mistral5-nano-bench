import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("BASE", "http://127.0.0.1:8080")
EFFORT = os.environ.get("EFFORT", "low")
REPEAT = int(os.environ.get("REPEAT", "3"))
PARALLEL = int(os.environ.get("PARALLEL", "4"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))


def ask(prompt):
    body = {
        "model": os.environ.get("MODEL", "default"),
        "messages": [{"role": "user", "content": prompt}],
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
    message = choice["message"]
    return {"prompt": prompt, "text": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
            "finish": choice["finish_reason"], "completion_tokens": data["usage"]["completion_tokens"],
            "seconds": round(time.time() - t, 2)}


def main(label, prompts_path):
    prompts = [p if isinstance(p, str) else p["prompt"] for p in json.load(open(prompts_path, encoding="utf-8"))]
    jobs = [p for _ in range(REPEAT) for p in prompts]
    with ThreadPoolExecutor(PARALLEL) as pool:
        replies = list(pool.map(ask, jobs))
    os.makedirs("results", exist_ok=True)
    out = {"label": label, "settings": {"repeat": REPEAT, "parallel": PARALLEL, "temperature": 1.0, "top_p": 1.0,
           "min_p": 0.005, "reasoning_effort": EFFORT, "max_tokens": MAX_TOKENS, "system_prompt": None},
           "replies": replies}
    json.dump(out, open(f"results/{label}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(label, len(replies), "replies,", sum(r["finish"] == "length" for r in replies), "hit max_tokens,",
          sum(not r["text"].strip() for r in replies), "empty answers", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
