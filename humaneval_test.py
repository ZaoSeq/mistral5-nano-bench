import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("BASE", "http://127.0.0.1:8080")
EFFORT = os.environ.get("EFFORT", "low")
PARALLEL = int(os.environ.get("PARALLEL", "8"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8192"))
TIMEOUT = int(os.environ.get("TIMEOUT", "60"))
TEMPLATE = "Complete the following Python function. Reply with one Python code block that contains the full function, including imports.\n\n```python\n{prompt}\n```"


def extract(text, entry_point):
    """取含有目標函式的最後一個程式碼區塊；沒有區塊時用整段文字。"""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    matching = [b for b in blocks if f"def {entry_point}" in b]
    return (matching or blocks or [text])[-1]


def run_tests(item, code):
    """在獨立的暫存目錄與子程序執行；題目前文先執行，保留它定義的匯入與輔助函式。"""
    program = f"{item['prompt']}\n    pass\n\n{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        try:
            p = subprocess.run([sys.executable, "-E", path], cwd=folder, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=TIMEOUT, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return p.returncode == 0, p.stderr.strip()[-300:]


def ask(item):
    body = {
        "model": os.environ.get("MODEL", "default"),
        "messages": [{"role": "user", "content": TEMPLATE.format(prompt=item["prompt"].rstrip())}],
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
    return {"task_id": item["task_id"], "text": choice["message"].get("content") or "", "finish": choice["finish_reason"],
            "completion_tokens": data["usage"]["completion_tokens"], "seconds": round(time.time() - t, 2)}


def regrade(results_path, path):
    """重新評分已存的結果檔，不重新生成。"""
    items = {i["task_id"]: i for i in json.load(open(path, encoding="utf-8"))}
    out = json.load(open(results_path, encoding="utf-8"))
    with ThreadPoolExecutor(4) as pool:
        graded = list(pool.map(lambda r: run_tests(items[r["task_id"]], extract(r["text"], items[r["task_id"]]["entry_point"])), out["rows"]))
    for row, (passed, error) in zip(out["rows"], graded):
        row.update(passed=passed, error=error)
    out["passed"] = sum(r["passed"] for r in out["rows"])
    out["pass_pct"] = round(out["passed"] / len(out["rows"]) * 100, 1)
    json.dump(out, open(results_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(results_path, f"{out['passed']}/{len(out['rows'])} = {out['pass_pct']}%")


def main(label, path):
    items = json.load(open(path, encoding="utf-8"))
    canonical = label == "canonical"
    t = time.time()
    if canonical:
        rows = [{"task_id": i["task_id"], "text": i["prompt"] + i["canonical_solution"], "finish": "stop", "completion_tokens": 0} for i in items]
    else:
        with ThreadPoolExecutor(PARALLEL) as pool:
            rows = list(pool.map(ask, items))
    wall = time.time() - t
    with ThreadPoolExecutor(4) as pool:
        graded = list(pool.map(lambda pair: run_tests(pair[0], pair[1]["text"] if canonical else extract(pair[1]["text"], pair[0]["entry_point"])), zip(items, rows)))
    for row, (passed, error) in zip(rows, graded):
        row.update(passed=passed, error=error)
    passed = sum(r["passed"] for r in rows)
    out = {"label": label, "settings": {"parallel": PARALLEL, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005,
           "reasoning_effort": EFFORT, "max_tokens": MAX_TOKENS, "test_timeout_s": TIMEOUT, "template": TEMPLATE},
           "tasks": len(rows), "passed": passed, "pass_pct": round(passed / len(rows) * 100, 1),
           "hit_max_tokens": sum(r["finish"] == "length" for r in rows), "generation_wall_s": round(wall, 1),
           "completion_tokens": sum(r["completion_tokens"] for r in rows), "rows": rows}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/{label}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(label, f"{passed}/{len(rows)} = {out['pass_pct']}%, hit max_tokens {out['hit_max_tokens']}", flush=True)
    print("failed:", [(r["task_id"], r["error"][-80:]) for r in rows if not r["passed"]][:20])


if __name__ == "__main__":
    if sys.argv[1] == "--regrade":
        regrade(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2])
