"""Interleaves rounds of bench_once.py across builds, then prints speedups
of each build against main with 95% bootstrap intervals, and whether each
build's outputs are byte-identical to main's."""
import json, os, random, statistics, subprocess, sys

builds = sys.argv[1].split(",")
rounds = int(sys.argv[2])
hopper = sys.argv[3]
data = {b: [] for b in builds}
for r in range(rounds):
    order = builds[r % len(builds):] + builds[:r % len(builds)]
    if r % 2:
        order = order[::-1]
    for b in order:
        py = os.path.join("venvs", b, "bin", "python")
        res = subprocess.run([py, "-I", "bench/bench_once.py", hopper], capture_output=True, text=True, check=True)
        data[b].append(json.loads(res.stdout))
    print(f"round {r + 1}/{rounds} done", flush=True)
json.dump(data, open("results.json", "w"), indent=1)

rng = random.Random(0)
def boot(a, b):
    ests = []
    for _ in range(2000):
        sa = [rng.choice(a) for _ in a]
        sb = [rng.choice(b) for _ in b]
        ests.append(statistics.median(sa) / statistics.median(sb))
    ests.sort()
    return ests[50], ests[1949]

workloads = list(data["main"][0])
lines = ["| workload | main ms | " + " | ".join(b for b in builds[1:]) + " |",
         "|---|---|" + "---|" * (len(builds) - 1)]
identical = {b: True for b in builds[1:]}
for w in workloads:
    m = [d[w]["ms"] for d in data["main"]]
    row = f"| {w} | {statistics.median(m):.2f} |"
    for b in builds[1:]:
        x = [d[w]["ms"] for d in data[b]]
        lo, hi = boot(m, x)
        same = all(d[w]["hash"] == data["main"][0][w]["hash"] for d in data[b])
        identical[b] &= same
        row += f" {statistics.median(m) / statistics.median(x):.3f}x [{lo:.3f}-{hi:.3f}]{'' if same else ' DIFFERENT OUTPUT'} |"
    lines.append(row)
lines.append("")
for b, ok in identical.items():
    lines.append(f"{b}: outputs {'byte-identical to main on every workload' if ok else 'DIFFER from main'}")
text = "\n".join(lines)
print(text)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")
