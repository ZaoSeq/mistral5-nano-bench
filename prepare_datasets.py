import csv
import io
import json
import urllib.request

MTBENCH = ("ZoneTwelve/mt-bench-tw", "4a369203d03cd843c4375bf9f1b79689746f2332")
TMMLU = ("ikala/tmmluplus", "639a64db464b4661feb91817b9edfe43932bdf18")
HUMANEVAL = ("evalplus/humanevalplus", "d32357cf319e50e9c8d8dab5ea876c72b0fd321b")
EXCLUDED_HUMANEVAL = {"HumanEval/32"}


def fetch(repo, rev, path):
    return urllib.request.urlopen(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}").read()


def mtbench():
    """MT-Bench-TW 80 題，只取第一輪。"""
    rows = [json.loads(line) for line in fetch(*MTBENCH, "questions.jsonl").decode("utf-8").splitlines() if line.strip()]
    return [{"id": r["question_id"], "category": r["category"], "prompt": r["turns"][0]} for r in rows]


def tmmlu(per_subject=10):
    """TMMLU+ 每科 test 的前 per_subject 題。"""
    repo, rev = TMMLU
    files = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/data"))
    subjects = sorted(f["path"][5:-9] for f in files if f["path"].endswith("_test.csv"))
    out = []
    for s in subjects:
        rows = list(csv.DictReader(io.StringIO(fetch(repo, rev, f"data/{s}_test.csv").decode("utf-8-sig"))))
        out += [{"subject": s, "index": i, "question": r["question"], "A": r["A"], "B": r["B"], "C": r["C"], "D": r["D"],
                 "answer": r["answer"].strip()} for i, r in enumerate(rows[:per_subject])]
    return out


def humaneval():
    """HumanEval+ 164 題，排除資料集測試連標準解答都不通過的題目。"""
    import pandas
    repo, rev = HUMANEVAL
    files = [f["path"] for f in json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=true"))]
    df = pandas.read_parquet(io.BytesIO(fetch(repo, rev, next(f for f in files if f.endswith(".parquet")))))
    rows = df[["task_id", "prompt", "entry_point", "canonical_solution", "test"]].to_dict("records")
    return [r for r in rows if r["task_id"] not in EXCLUDED_HUMANEVAL]


def main():
    for name, rows in (("mtbench-tw-turn1.json", mtbench()), ("tmmluplus-670.json", tmmlu()), ("humanevalplus-163.json", humaneval())):
        json.dump(rows, open(name, "w", encoding="utf-8"), ensure_ascii=False)
        print(name, len(rows))


if __name__ == "__main__":
    main()
