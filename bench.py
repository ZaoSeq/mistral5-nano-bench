import json, os, statistics, subprocess, sys, threading, time, urllib.request

BASE = os.environ.get("BASE", "http://127.0.0.1:8080")
LABEL = sys.argv[1]
MODEL = os.environ.get("MODEL", "default")
EFFORT = os.environ.get("EFFORT", "low")
REPEAT = int(os.environ.get("REPEAT", "3"))
LEVELS = [int(x) for x in os.environ.get("LEVELS", "1,2,4,8").split(",")]
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1024"))
PROMPTS = {
    "zh": "請用繁體中文寫一篇約 600 字的文章，介紹 GPU 雲端租用對小型 AI 團隊的好處，分成三個段落。",
    "en": "Write an article of about 450 words in English about the benefits of renting cloud GPUs for small AI teams, in three paragraphs.",
    "code": "Implement an LRU cache class in Python with get and put methods, type hints and docstrings, followed by pytest unit tests. Output only code.",
}


def one(kind, sink):
    """串流一個請求；思考與回答的 token 都算在解碼速度裡，首字延遲取第一個思考或回答片段。"""
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPTS[kind]}],
        "max_tokens": MAX_TOKENS,
        "temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "reasoning_effort": EFFORT,
        "chat_template_kwargs": {"reasoning_effort": EFFORT},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    answer_first = None
    usage = None
    chunks = 0
    reasoning, text = [], []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                piece = delta.get("content") or ""
                if think or piece:
                    chunks += 1
                    if first is None:
                        first = time.time() - t0
                if think:
                    reasoning.append(think)
                if piece:
                    text.append(piece)
                    if answer_first is None:
                        answer_first = time.time() - t0
    end = time.time() - t0
    tokens = usage["completion_tokens"] if usage else chunks
    first = first or 0
    sink.append({"ttft_s": round(first, 3), "answer_start_s": round(answer_first, 2) if answer_first else None,
                 "tokens": tokens, "total_s": round(end, 2),
                 "decode_tok_s": round(tokens / (end - first), 1) if end > first else None,
                 "reasoning": "".join(reasoning), "text": "".join(text)})


def resources():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    mem = subprocess.run(["free", "-m"], capture_output=True, text=True).stdout.splitlines()[1].split()
    return {"vram_used_total_mib": gpu, "ram_used_mib": mem[2], "ram_total_mib": mem[1]}


def main():
    one("zh", [])
    out = {"label": LABEL, "effort": EFFORT, "max_tokens": MAX_TOKENS, "resources_idle": resources(), "single": {}, "queue": {}}
    for kind in PROMPTS:
        runs = []
        for _ in range(REPEAT):
            sink = []
            one(kind, sink)
            runs.append(sink[0])
        out["single"][kind] = {
            "decode_tok_s_median": statistics.median(r["decode_tok_s"] for r in runs),
            "ttft_s_median": statistics.median(r["ttft_s"] for r in runs),
            "tokens": [r["tokens"] for r in runs],
            "runs": runs,
        }
        s = out["single"][kind]
        print(f"{kind}: decode {s['decode_tok_s_median']} tok/s, ttft {s['ttft_s_median']}s, tokens {s['tokens']}", flush=True)
    out["resources_after"] = resources()
    for n in LEVELS:
        sink = []
        threads = [threading.Thread(target=one, args=("zh", sink)) for _ in range(n)]
        t0 = time.time()
        [t.start() for t in threads]
        [t.join() for t in threads]
        wall = time.time() - t0
        total = sum(r["tokens"] for r in sink)
        out["queue"][n] = {"wall_s": round(wall, 2), "aggregate_tok_s": round(total / wall, 1),
                           "ttft_s": sorted(r["ttft_s"] for r in sink),
                           "per_request_decode_tok_s": sorted(r["decode_tok_s"] for r in sink)}
        print("concurrency", n, json.dumps(out["queue"][n]), flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/{LABEL}.json", "w"), ensure_ascii=False, indent=1)


main()
