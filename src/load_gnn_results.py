"""Add the GNN's validation scores to Neo4j: one Run per seed, on existing Gap nodes.

Usage:  python src/load_gnn_results.py [--dry-run]
Run load_results.py first: the scores attach to Gap nodes that must already exist.
"""
import getpass
import os
import sys

import numpy as np

from aggregate_seeds import finished_runs
from load_neo4j import URI, USER
from load_results import BATCH, gap_key
from make_split import SPLIT_FILE, read

ADD_SCORES = """
UNWIND $rows AS row
MATCH (g:Gap {key: row.gap})
MERGE (run:Run {method: row.method})
SET run.model = 'egnn-v1', run.seed = row.seed, run.checkpoint_step = row.step
MERGE (run)-[s:SCORED]->(g)
SET s.rmsd = row.rmsd, s.spacing_error = row.spacing_error
"""
STORED = """
MATCH (run:Run)-[s:SCORED]->(g:Gap) WHERE run.method IN $methods
RETURN run.method AS method, count(s) AS scored, avg(s.rmsd) AS rmsd
ORDER BY method
"""
# GNN scores may only touch validation proteins: the test set stays unopened.
OUTSIDE = """
MATCH (run:Run)-[:SCORED]->(g:Gap) WHERE run.method IN $methods
MATCH (p:Protein {entry: g.entry}) WHERE p.split <> 'validation'
RETURN count(*) AS wrong
"""


def build_rows():
    validation = {r["entry"] for r in read(SPLIT_FILE) if r["split"] == "validation"}
    rows = []
    for run, config in finished_runs():
        seed = config["settings"]["seed"]
        step = int(read_step(run))
        for r in read(run / "validation_scores.csv"):
            if r["entry"] not in validation:
                sys.exit(f"{run.name} holds a protein outside validation: {r['entry']}")
            rows.append({"gap": gap_key(r), "method": f"egnn-v1 seed {seed}",
                         "seed": seed, "step": step, "rmsd": float(r["egnn rmsd"]),
                         "spacing_error": float(r["egnn spacing error"])})
    return rows


def read_step(run):
    import json
    return json.loads((run / "samples.json").read_text(encoding="utf-8"))["step"]


def summary(rows):
    methods = sorted({r["method"] for r in rows})
    return {m: (sum(r["method"] == m for r in rows),
                float(np.mean([r["rmsd"] for r in rows if r["method"] == m])))
            for m in methods}


def main():
    rows = build_rows()
    if not rows:
        sys.exit("no finished run yet")
    expected = summary(rows)
    print("computed in Python (runs, regions, mean RMSD over regions):")
    for method, (count, value) in expected.items():
        print(f"  {method:18s} {count:4d}  {value:.3f}")
    if "--dry-run" in sys.argv:
        print("example row:", rows[0])
        print("dry run: nothing was sent to the database")
        return

    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError, ServiceUnavailable

    password = os.environ.get("NEO4J_PASSWORD") or getpass.getpass(
        f"password for Neo4j user '{USER}' (typing stays hidden): ")
    try:
        with GraphDatabase.driver(URI, auth=(USER, password)) as driver:
            driver.verify_connectivity()
            for i in range(0, len(rows), BATCH):
                driver.execute_query(ADD_SCORES, rows=rows[i:i + BATCH])
            methods = list(expected)
            stored = {r["method"]: (r["scored"], r["rmsd"]) for r in
                      driver.execute_query(STORED, methods=methods).records}
            wrong = driver.execute_query(OUTSIDE, methods=methods).records[0]["wrong"]
    except AuthError:
        sys.exit("login refused: check the user name and password")
    except ServiceUnavailable:
        sys.exit(f"no database answered at {URI}: is the instance started?")
    print("stored in Neo4j:")
    for method, (count, value) in stored.items():
        print(f"  {method:18s} {count:4d}  {value:.3f}")
    same = stored.keys() == expected.keys() and all(
        stored[m][0] == expected[m][0] and abs(stored[m][1] - expected[m][1]) < 1e-6
        for m in expected)
    print("counts and means:", "PASS" if same else "FAIL",
          "  validation only:", "PASS" if wrong == 0 else "FAIL")


if __name__ == "__main__":
    main()
