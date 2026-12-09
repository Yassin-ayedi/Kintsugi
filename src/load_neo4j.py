"""Copy proteins from their .npz files into Neo4j, then check what was stored.

Usage:  python src/load_neo4j.py [ENTRY | --all] [--dry-run]
The data flows one way, .npz -> Neo4j. The model never reads from the database.
"""
import csv
import getpass
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROTEINS = ROOT / "data" / "processed"
MANIFEST = ROOT / "data" / "manifest.csv"
URI = os.environ.get("NEO4J_URI", "neo4j://127.0.0.1:7687")
USER = os.environ.get("NEO4J_USER", "neo4j")
CUTOFF = 8.0

# A uniqueness rule also creates an index, which makes MERGE and MATCH fast.
CONSTRAINTS = [
    "CREATE CONSTRAINT protein_entry IF NOT EXISTS "
    "FOR (p:Protein) REQUIRE p.entry IS UNIQUE",
    "CREATE CONSTRAINT residue_key IF NOT EXISTS "
    "FOR (r:Residue) REQUIRE r.key IS UNIQUE",
]

# $names are parameters: values travel separately from the query text.
# UNWIND turns a list into rows, so one query writes many things at once.
ADD_PROTEIN = """
MERGE (p:Protein {entry: $entry})
SET p.resolution = $resolution, p.length = $length
"""
ADD_RESIDUES = """
MATCH (p:Protein {entry: $entry})
UNWIND $rows AS row
MERGE (r:Residue {key: row.key})
SET r.index = row.index, r.seq_id = row.seq_id, r.aa = row.aa,
    r.x = row.x, r.y = row.y, r.z = row.z
MERGE (p)-[:HAS_RESIDUE]->(r)
"""
ADD_NEXT = """
UNWIND $rows AS row
MATCH (a:Residue {key: row.a}), (b:Residue {key: row.b})
MERGE (a)-[:NEXT]->(b)
"""
ADD_CONTACTS = """
UNWIND $rows AS row
MATCH (a:Residue {key: row.a}), (b:Residue {key: row.b})
MERGE (a)-[c:CONTACT]->(b)
SET c.distance = row.distance, c.seq_sep = row.seq_sep, c.cutoff = $cutoff
"""
COUNT = """
MATCH (:Protein {entry: $entry})-[:HAS_RESIDUE]->(r:Residue)
RETURN count(r) AS residues,
       sum(COUNT { (r)-[:NEXT]->() }) AS next,
       sum(COUNT { (r)-[:CONTACT]->() }) AS contacts
"""


def build_rows(entry):
    """Turn the arrays of one protein into plain Python rows."""
    data = np.load(PROTEINS / f"{entry}.npz")
    xyz = data["xyz"].astype(float)
    n = len(xyz)
    residues = [{"key": f"{entry}:{i}", "index": i,
                 "seq_id": int(data["positions"][i]), "aa": str(data["residues"][i]),
                 "x": float(xyz[i, 0]), "y": float(xyz[i, 1]), "z": float(xyz[i, 2])}
                for i in range(n)]
    chain = [{"a": f"{entry}:{i}", "b": f"{entry}:{i + 1}"} for i in range(n - 1)]
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    # triu(..., 2): each pair once, low to high index, direct neighbours left out
    pairs = np.argwhere(np.triu(dist < CUTOFF, 2))
    contacts = [{"a": f"{entry}:{i}", "b": f"{entry}:{j}",
                 "distance": float(dist[i, j]), "seq_sep": int(j - i)}
                for i, j in pairs]
    with MANIFEST.open(newline="") as f:
        info = next(r for r in csv.DictReader(f) if r["entry"] == entry)
    protein = {"entry": entry, "resolution": float(info["resolution"]), "length": n}
    return protein, residues, chain, contacts


def expected_counts(residues, chain, contacts):
    return {"residues": len(residues), "next": len(chain), "contacts": len(contacts)}


def load(driver, entry, protein, residues, chain, contacts):
    """Write one protein and return the counts the database reports for it."""
    driver.execute_query(ADD_PROTEIN, **protein)
    driver.execute_query(ADD_RESIDUES, entry=entry, rows=residues)
    driver.execute_query(ADD_NEXT, rows=chain)
    driver.execute_query(ADD_CONTACTS, rows=contacts, cutoff=CUTOFF)
    return driver.execute_query(COUNT, entry=entry).records[0].data()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--all" in sys.argv:
        entries = sorted(p.stem for p in PROTEINS.glob("*.npz"))
    else:
        entries = [(args[0] if args else "1TVQ").upper()]
        if not (PROTEINS / f"{entries[0]}.npz").exists():
            sys.exit(f"{entries[0]} is not among the processed proteins")

    prepared = {entry: build_rows(entry) for entry in entries}
    totals = {"residues": 0, "next": 0, "contacts": 0}
    for protein, residues, chain, contacts in prepared.values():
        for key, value in expected_counts(residues, chain, contacts).items():
            totals[key] += value
    print(f"proteins: {len(entries)}")
    print("computed in Python:", totals)
    if "--dry-run" in sys.argv:
        first = prepared[entries[0]]
        print("example residue:", first[1][0])
        print("example contact:", first[3][0])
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
            stored = {"residues": 0, "next": 0, "contacts": 0}
            wrong = []
            for number, entry in enumerate(entries, 1):
                protein, residues, chain, contacts = prepared[entry]
                counts = load(driver, entry, protein, residues, chain, contacts)
                if counts != expected_counts(residues, chain, contacts):
                    wrong.append(entry)
                for key in stored:
                    stored[key] += counts[key]
                print(f"  {number:3d}/{len(entries)}  {entry}  {counts}")
    except AuthError:
        sys.exit("login refused: check the user name and password")
    except ServiceUnavailable:
        sys.exit(f"no database answered at {URI}: is the instance started?")
    print("stored in Neo4j:   ", stored)
    print("check:", "PASS" if not wrong else f"FAIL for {', '.join(wrong)}")


if __name__ == "__main__":
    main()
