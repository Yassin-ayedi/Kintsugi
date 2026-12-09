"""Add the fixed gaps and the baseline scores to Neo4j, then check them.

Usage:  python src/load_results.py [--dry-run]
Run load_neo4j.py --all first: gaps link to residues that must already exist.
"""
import csv
import getpass
import os
import sys
from collections import defaultdict

from load_neo4j import ROOT, URI, USER

GAP_FILE = ROOT / "data" / "gaps_pilot.csv"
SCORE_FILE = ROOT / "outputs" / "baseline_scores.csv"
METHODS = ("straight line", "geometry repair")
BATCH = 1000

CONSTRAINTS = [
    "CREATE CONSTRAINT gap_key IF NOT EXISTS FOR (g:Gap) REQUIRE g.key IS UNIQUE",
    "CREATE CONSTRAINT run_method IF NOT EXISTS FOR (r:Run) REQUIRE r.method IS UNIQUE",
]
ADD_GAPS = """
UNWIND $rows AS row
MERGE (g:Gap {key: row.key})
SET g.entry = row.entry, g.length = row.length, g.start_index = row.start_index
WITH g, row
UNWIND row.residues AS residue_key
MATCH (r:Residue {key: residue_key})
MERGE (g)-[:HIDES]->(r)
"""
ADD_SCORES = """
UNWIND $rows AS row
MATCH (g:Gap {key: row.gap})
MERGE (run:Run {method: row.method})
MERGE (run)-[s:SCORED]->(g)
SET s.rmsd = row.rmsd, s.spacing_error = row.spacing_error
"""
# $methods keeps these checks to the baselines; model runs are loaded separately.
COUNTS = """
RETURN COUNT { (:Gap) } AS gaps,
       COUNT { (:Gap)-[:HIDES]->() } AS hides,
       COUNT { MATCH (r:Run) WHERE r.method IN $methods } AS runs,
       COUNT { MATCH (r:Run)-[:SCORED]->() WHERE r.method IN $methods } AS scored
"""
MEANS = """
MATCH (run:Run)-[s:SCORED]->(g:Gap) WHERE run.method IN $methods
RETURN run.method AS method, g.length AS length, avg(s.rmsd) AS rmsd
ORDER BY length, method
"""


def gap_key(row):
    return f"{row['entry']}:{row['length']}:{row['start_index']}"


def build_rows():
    gaps = []
    with GAP_FILE.open(newline="") as f:
        for row in csv.DictReader(f):
            start, length = int(row["start_index"]), int(row["length"])
            gaps.append({"key": gap_key(row), "entry": row["entry"], "length": length,
                         "start_index": start,
                         "residues": [f"{row['entry']}:{i}"
                                      for i in range(start, start + length)]})
    scores = []
    with SCORE_FILE.open(newline="") as f:
        for row in csv.DictReader(f):
            scores += [{"gap": gap_key(row), "method": m,
                        "rmsd": float(row[f"{m} rmsd"]),
                        "spacing_error": float(row[f"{m} spacing error"])}
                       for m in METHODS]
    return gaps, scores


def mean_rmsd(gaps, scores):
    """Average over gaps for each (length, method), to compare with the database."""
    length_of = {g["key"]: g["length"] for g in gaps}
    values = defaultdict(list)
    for s in scores:
        values[length_of[s["gap"]], s["method"]].append(s["rmsd"])
    return {key: sum(v) / len(v) for key, v in values.items()}


def main():
    gaps, scores = build_rows()
    if {g["key"] for g in gaps} != {s["gap"] for s in scores}:
        sys.exit("the gap list and the score file do not describe the same gaps")
    expected = {"gaps": len(gaps), "hides": sum(len(g["residues"]) for g in gaps),
                "runs": len(METHODS), "scored": len(scores)}
    means = mean_rmsd(gaps, scores)
    print("computed in Python:", expected)
    print("mean RMSD over gaps (A):")
    for (length, method), value in sorted(means.items()):
        print(f"  length {length:2d}  {method:16s} {value:.3f}")
    if "--dry-run" in sys.argv:
        print("dry run: nothing was sent to the database")
        return

    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError, ServiceUnavailable

    password = os.environ.get("NEO4J_PASSWORD") or getpass.getpass(
        f"password for Neo4j user '{USER}' (typing stays hidden): ")
    try:
        with GraphDatabase.driver(URI, auth=(USER, password)) as driver:
            driver.verify_connectivity()
            for query in CONSTRAINTS:
                driver.execute_query(query)
            for query, rows in ((ADD_GAPS, gaps), (ADD_SCORES, scores)):
                for i in range(0, len(rows), BATCH):
                    driver.execute_query(query, rows=rows[i:i + BATCH])
            methods = list(METHODS)
            stored = driver.execute_query(COUNTS, methods=methods).records[0].data()
            stored_means = {(r["length"], r["method"]): r["rmsd"] for r in
                            driver.execute_query(MEANS, methods=methods).records}
    except AuthError:
        sys.exit("login refused: check the user name and password")
    except ServiceUnavailable:
        sys.exit(f"no database answered at {URI}: is the instance started?")
    print("stored in Neo4j:   ", stored)
    same_means = (stored_means.keys() == means.keys()
                  and all(abs(stored_means[k] - means[k]) < 1e-6 for k in means))
    print("counts:", "PASS" if stored == expected else "FAIL",
          "  mean RMSD:", "PASS" if same_means else "FAIL")


if __name__ == "__main__":
    main()
