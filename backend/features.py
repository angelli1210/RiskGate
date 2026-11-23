"""RiskGate feature contract: ApacheJIT single-commit features from GitHub REST API files[].

Input: the `files` list of GET /repos/{o}/{r}/commits/{sha}
       (filename, additions, deletions, status, previous_filename optional).
Output: la, ld, nf, nd, ns, ent computed the way apachejit_total.csv has them.

Verified definitions (holdout of 210 dev commits, year <= 2016, see CONTRACT.md):
  - every file counts (no .java/test filter); rename detection as GitHub/git -M gives it
  - la / ld = sum of additions / deletions (binary files are 0)
  - nf      = len(files)  (a rename is one entry)
  - key     = git numstat display path: filename, or for a rename git's
              pprint_rename string "pfx{old => new}sfx" / "old => new"
  - nd      = distinct key.split('/')[-2]  (NAME of the parent dir, not full path;
              a root-level file is keyed by its own name)
  - ns      = distinct key.split('/')[0]   (a root-level file is its own subsystem)
  - ent     = Shannon entropy, base 2, NOT normalized, over additions+deletions per file
"""
import math

MAX_FILES = 100
MAX_LINES = 10_000


def git_rename_str(a, b):
    """Port of git diff.c pprint_rename (unquoted paths)."""
    # ponytail: no C-quoting of non-ASCII/quote/backslash paths; none occur in ApacheJIT dev commits
    la_, lb = len(a), len(b)
    pfx = i = 0
    while i < la_ and i < lb and a[i] == b[i]:
        if a[i] == "/":
            pfx = i + 1
        i += 1
    A, B, adj, sfx = a + "\0", b + "\0", 1 if pfx else 0, 0
    oa, ob = la_, lb
    while pfx - adj <= oa and pfx - adj <= ob and A[oa] == B[ob]:
        if A[oa] == "/":
            sfx = la_ - oa
        oa, ob = oa - 1, ob - 1
    am, bm = max(la_ - pfx - sfx, 0), max(lb - pfx - sfx, 0)
    if pfx + sfx:
        return f"{a[:pfx]}{{{a[pfx:pfx + am]} => {b[pfx:pfx + bm]}}}{a[la_ - sfx:]}"
    return f"{a} => {b}"


def _key(f):
    old = f.get("previous_filename")
    return git_rename_str(old, f["filename"]) if old and old != f["filename"] else f["filename"]


def compute_features(files):
    keys = [_key(f) for f in files]
    adds = [f.get("additions") or 0 for f in files]
    dels = [f.get("deletions") or 0 for f in files]
    mass = [a + d for a, d in zip(adds, dels)]
    tot = sum(mass)
    ent = -sum(m / tot * math.log2(m / tot) for m in mass if m) if tot else 0.0
    return {
        "la": sum(adds),
        "ld": sum(dels),
        "nf": len(files),
        "nd": len({k.split("/")[-2] if "/" in k else k for k in keys}),
        "ns": len({k.split("/")[0] for k in keys}),
        "ent": ent,
    }


def in_training_scope(files):
    """(ok, reasons). ApacheJIT kept only commits touching .java, <=100 files, <=10,000 changed lines."""
    reasons = []
    if not files:
        reasons.append("no files (merge commit or empty diff)")
    if not any(f["filename"].endswith(".java") or (f.get("previous_filename") or "").endswith(".java")
               for f in files):
        reasons.append("no .java file touched")
    if len(files) > MAX_FILES:
        reasons.append(f"more than {MAX_FILES} files ({len(files)})")
    lines = sum((f.get("additions") or 0) + (f.get("deletions") or 0) for f in files)
    if lines > MAX_LINES:
        reasons.append(f"more than {MAX_LINES} changed lines ({lines})")
    return (not reasons, reasons)


# ---------------------------------------------------------------- self-check
def _numstat_to_api(entry):
    """git numstat display path -> GitHub API file dict (undo pprint_rename)."""
    p = entry["path"]
    f = {"additions": entry["added"] or 0, "deletions": entry["deleted"] or 0, "status": "modified"}
    if " => " not in p:
        f["filename"] = p
        return f
    if "{" in p:
        pre, rest = p.split("{", 1)
        mid, suf = rest.split("}", 1)
        old_mid, new_mid = mid.split(" => ")
        old, new = pre + old_mid + suf, pre + new_mid + suf
        old, new = old.replace("//", "/"), new.replace("//", "/")  # empty side, e.g. "a/{ => b}/X"
    else:
        old, new = p.split(" => ")
    f.update(filename=new, previous_filename=old, status="renamed")
    return f


def _check(fcheck_dir):
    import glob, json, os
    names = ("la", "ld", "nf", "nd", "ns")
    n = 0
    for path in sorted(glob.glob(os.path.join(fcheck_dir, "local", "*.json"))):
        d = json.load(open(path, encoding="utf-8"))
        files = [_numstat_to_api(e) for e in d["files_renames"]]
        got, want = compute_features(files), d["csv"]
        ok = all(got[k] == want[k] for k in names) and abs(got["ent"] - want["ent"]) < 1e-6
        print(f"local {d['commit_id'][:8]} {d['project']:<24} "
              + " ".join(f"{k}={got[k]}" for k in names) + f" ent={got['ent']:.6f}  {'OK' if ok else 'MISMATCH ' + str(want)}")
        assert ok, d["commit_id"]
        assert in_training_scope(files)[0], d["commit_id"]
        n += 1
    m = 0
    for path in sorted(glob.glob(os.path.join(fcheck_dir, "commits", "*.json"))):
        api = json.load(open(path, encoding="utf-8"))
        if "files" not in api:
            continue
        sha = os.path.basename(path)[:-5]
        want = json.load(open(os.path.join(fcheck_dir, "local", sha + ".json"), encoding="utf-8"))["csv"]
        got = compute_features(api["files"])
        assert all(got[k] == want[k] for k in names) and abs(got["ent"] - want["ent"]) < 1e-6, sha
        m += 1
    print(f"numstat-derived: {n}/{n} match on all 6 features; real GitHub API files[]: {m}/{m} match")
    assert n >= 5


if __name__ == "__main__":
    import sys
    # pprint_rename strings taken from git's own numstat output
    assert git_rename_str("src/test/resources/.keystore", "src/test/resources/ks.keystore") == \
        "src/test/resources/{.keystore => ks.keystore}"
    assert git_rename_str("a.txt", "b.txt") == "a.txt => b.txt"
    assert git_rename_str("x/kahadb/T.java", "y/T.java") == "{x/kahadb => y}/T.java"
    # two root files = two subsystems and two "directories"; same-named dirs in different modules = one dir
    f = compute_features([{"filename": "CHANGES.txt", "additions": 1, "deletions": 0},
                          {"filename": "pom.xml", "additions": 1, "deletions": 0},
                          {"filename": "a/x/util/A.java", "additions": 2, "deletions": 0},
                          {"filename": "b/y/util/B.java", "additions": 2, "deletions": 0}])
    assert (f["nf"], f["nd"], f["ns"]) == (4, 3, 4), f
    assert compute_features([{"filename": "A.java", "additions": 5, "deletions": 5}])["ent"] == 0.0
    assert in_training_scope([{"filename": "README.md", "additions": 1, "deletions": 0}]) == (False, ["no .java file touched"])
    assert not in_training_scope([{"filename": "A.java", "additions": 10_001, "deletions": 0}])[0]
    import os
    # default: tests/fixtures/features/ (20 dev commits: git numstat -M + dataset values)
    _check(sys.argv[1] if len(sys.argv) > 1 else
           os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures", "features"))
    print("self-check ok")
