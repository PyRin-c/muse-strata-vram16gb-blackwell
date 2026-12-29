"""Check the committed data and recompute the paired decode rates. Python 3.10+."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ("ja", "python", "retrieval")
PAIRS = range(1, 5)


def read(name, keys):
    with (HERE / name).open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    table = {tuple(row[k] for k in keys): row for row in rows}
    if len(rows) != len(table):
        raise ValueError(f"Duplicate key in {name}")
    return table


def check(runs, memory):
    for i in PAIRS:
        ref, opt = f"Sx{i}", f"F{i}"
        for task in CASES:
            a, b = runs[ref, task], runs[opt, task]
            for field in ("seed", "input_sha", "output_sha", "steps_sha", "n", "tokens", "rounds"):
                if not a[field] or a[field] != b[field]:
                    raise ValueError(f"Pair {i} {task} differs in {field}")
        for field in ("device_bytes", "dedicated_MiB", "shared_MiB"):
            if float(memory[opt,][field]) > float(memory[ref,][field]):
                raise ValueError(f"Pair {i} regressed in {field}")


def rates(runs, prefix, tasks, indices=PAIRS):
    rows = [runs[f"{prefix}{i}", task] for i in indices for task in tasks]
    tokens = sum(int(row["tokens"]) for row in rows)
    seconds = sum(float(row["seconds"]) for row in rows)
    rounds = sum(int(row["rounds"]) for row in rows)
    return tokens / seconds, seconds * 1000 / rounds


if __name__ == "__main__":
    data = read("round2_runs.csv", ("tag", "case"))
    check(data, read("round2_memory.csv", ("tag",)))
    print("Matched hashes and lengths. No increase in recorded memory peaks.")
    print("Task              Sx tok/s  F tok/s   ratio   Sx ms/round   F ms/round")
    for label, tasks in (("Japanese", CASES[:1]), ("Python", CASES[1:2]),
                         ("Sampling", CASES[:2]), ("Retrieval", CASES[2:]), ("All", CASES)):
        s, ms = rates(data, "Sx", tasks)
        f, mf = rates(data, "F", tasks)
        print(f"{label:16} {s:9.3f} {f:8.3f} {f/s:7.4f} {ms:13.4f} {mf:12.4f}")
    for i in PAIRS:
        s, _ = rates(data, "Sx", CASES[:2], [i])
        f, _ = rates(data, "F", CASES[:2], [i])
        print(f"Sampling pair {i}   {s:8.3f} {f:8.3f} {f/s:7.4f}")
