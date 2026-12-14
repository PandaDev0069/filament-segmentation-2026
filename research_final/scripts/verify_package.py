"""Verify an unpacked research_final snapshot in place. Standard library, no network or writes."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

root = Path(__file__).resolve().parent.parent
index = root / "SHA256SUMS.txt"
errors = []
total = 0
seen = set()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--git-snapshot", action="store_true",
                    help="Allow the two local-only files to be absent in a Git checkout.")
git_snapshot = parser.parse_args().git_snapshot
local_only = {"versions/first_edition.zip", "local_evaluation/structure/models/E4_affinity/last.pt"}
absent = set()


def check(ok, message):
    if not ok:
        errors.append(message)


def rows(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


for line in index.read_text(encoding="utf-8-sig").splitlines():
    expected, name = line.split("  ", 1)
    path = (root / name).resolve()
    if git_snapshot and name in local_only and not path.exists() and path.is_relative_to(root):
        check(path not in absent, f"Repeated local entry {name}")
        absent.add(path)
        print(f"Local-only file absent from checkout: {name}")
        continue
    if not path.is_relative_to(root) or not path.is_file() or name in seen:
        errors.append(f"Missing, unsafe or repeated entry {name}")
        continue
    seen.add(name)
    total += path.stat().st_size
    check(sha(path) == expected, f"SHA-256 mismatch {name}")

links = 0
for doc in [root / "README.md", *root.glob("*/*.md")]:
    content = doc.read_text(encoding="utf-8-sig")
    for href in re.findall(r"\]\(([^)\n]+)\)", content):
        url = urlsplit(href)
        if url.scheme or not url.path:
            continue
        target = (doc.parent / unquote(url.path)).resolve()
        if target in absent:
            continue
        check(target.is_relative_to(root) and target.exists(),
              f"Broken link {doc.name} -> {href}")
        links += 1

for folder, pattern in (("papers", "*.docx"), ("presentations", "*.pptx")):
    for office in (root / folder).glob(pattern):
        with ZipFile(office) as z:
            check(z.testzip() is None, f"Corrupt Office member in {office.name}")

registry = rows("research_data/experiment_registry.csv")
by_id = {row["id"]: row for row in registry}
check(len(registry) == len(by_id) == 303, "Unexpected registry size or duplicate IDs")
for row in rows("research_data/experiment_results.csv"):
    base = by_id[row["id"]]
    check(all(base[k] == v for k, v in row.items()), "Results mismatch " + row["id"])

readme = (root / "README.md").read_text(encoding="utf-8-sig")
late = rows("research_data/late_verification.csv")
check({x["id"] for x in late} == {"W4F", "W8F", "W4R", "W8R"} and len(late) == 4,
      "Unexpected late submission set")
for row in late:
    label = row["id"]
    local = by_id[label]
    run = by_id["LATE_" + label]
    check(row["ref"] == run["submission"] and row["status"].endswith(".COMPLETE")
          and row["test_images"] == "180" and row["overlap_pixels"] == "0",
          f"Invalid receipt {label}")
    check(all(float(row[col + "Score"]) == float(run[col]) for col in ("public", "private")),
          f"Score mismatch {label}")
    detail = [label, row["ref"], f'{int(row["instances"]):,}', f'{float(local["pq"]):.4f}',
              row["publicScore"], row["privateScore"]]
    check("|" + "|".join(detail) + "|" in readme, f"README mismatch {label}")

more=rows('local_evaluation/results.csv')
check(len(more)==26, 'Local result count')
for row in more:
    label=row['id']
    run=by_id['LATE2_'+label]
    check(row['ref']==run['submission'] and row['status'].endswith('.COMPLETE') and row['test_images']=='180' and row['overlap_pixels']=='0', f'Invalid receipt {label}')
    check(sha(root/'local_evaluation'/'submissions'/(label+'.csv'))==row['sha256'],f'Invalid digest {label}')
    check(all(float(row[col])==float(run[col]) for col in ('public','private')),f'Invalid scores {label}')
if errors:
    raise SystemExit("\n".join(errors))
print(f"Verified {len(seen)} files ({total:,} bytes), {links} local links, "
      f"{len(by_id)} registry entries and {len(late)+len(more)} late submission rows.")

