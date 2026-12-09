"""Add families and the data split to Neo4j, then check for leaks with a query.

Usage:  python src/load_families.py [--dry-run]
Run load_neo4j.py --all first: families link to proteins that must already exist.
"""
import getpass
import os
import sys

from group_families import FAMILY_FILE
from load_neo4j import URI, USER
from make_split import SPLIT_FILE, read

CONSTRAINT = ("CREATE CONSTRAINT family_key IF NOT EXISTS "
              "FOR (f:Family) REQUIRE f.key IS UNIQUE")
ADD_FAMILIES = """
UNWIND $rows AS row
MATCH (p:Protein {entry: row.entry})
MERGE (f:Family {key: row.key})
SET f.source = row.source, f.id = row.id, f.name = row.name
MERGE (p)-[:IN_FAMILY]->(f)
"""
ADD_SPLIT = """
UNWIND $rows AS row
MATCH (p:Protein {entry: row.entry})
SET p.split = row.split, p.group = row.group
"""
COUNTS = """
RETURN COUNT { (:Family) } AS families,
       COUNT { (:Protein)-[:IN_FAMILY]->(:Family) } AS links,
       COUNT { MATCH (p:Protein) WHERE p.split IS NOT NULL } AS proteins_split
"""
# Any family with members in two different parts of the split is a leak.
LEAKS = """
MATCH (a:Protein)-[:IN_FAMILY]->(f:Family)<-[:IN_FAMILY]-(b:Protein)
WHERE a.split <> b.split
RETURN count(DISTINCT f) AS leaking
"""


def main():
    families = [{**row, "key": f"{row['source']}:{row['id']}"}
                for row in read(FAMILY_FILE)]
    split = [{"entry": r["entry"], "split": r["split"], "group": int(r["group"])}
             for r in read(SPLIT_FILE)]
    expected = {"families": len({f["key"] for f in families}), "links": len(families),
                "proteins_split": len(split)}
    print("computed in Python:", expected)
    if "--dry-run" in sys.argv:
        print("example family link:", families[0])
        print("example split row:  ", split[0])
        print("dry run: nothing was sent to the database")
        return

    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError, ServiceUnavailable

    password = os.environ.get("NEO4J_PASSWORD") or getpass.getpass(
        f"password for Neo4j user '{USER}' (typing stays hidden): ")
    try:
        with GraphDatabase.driver(URI, auth=(USER, password)) as driver:
            driver.verify_connectivity()
            driver.execute_query(CONSTRAINT)
            driver.execute_query(ADD_FAMILIES, rows=families)
            driver.execute_query(ADD_SPLIT, rows=split)
            stored = driver.execute_query(COUNTS).records[0].data()
            leaking = driver.execute_query(LEAKS).records[0]["leaking"]
    except AuthError:
        sys.exit("login refused: check the user name and password")
    except ServiceUnavailable:
        sys.exit(f"no database answered at {URI}: is the instance started?")
    print("stored in Neo4j:   ", stored)
    print("families shared between parts:", leaking)
    print("counts:", "PASS" if stored == expected else "FAIL",
          "  leakage:", "PASS" if leaking == 0 else "FAIL")


if __name__ == "__main__":
    main()
