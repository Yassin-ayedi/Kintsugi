"""Read-only questions to Neo4j, for the interface's Database tab.

The model never imports this file: training and prediction read the coordinate
files. Every query below is fixed text. The only values that come from the page,
a protein code and a region key, travel separately as parameters, and every
query is sent in read mode.
"""
import time

from load_neo4j import URI, USER

QUERIES = {
    "nodes": "MATCH (n)\nRETURN labels(n)[0] AS name, count(*) AS total",
    "relationships": "MATCH ()-[r]->()\nRETURN type(r) AS name, count(*) AS total",
    "leaks": """MATCH (a:Protein)-[:IN_FAMILY]->(f:Family)<-[:IN_FAMILY]-(b:Protein)
WHERE a.split <> b.split
RETURN f.name AS family, a.entry AS first, b.entry AS second""",
    # an empty answer above only counts if the families and the split are there
    "leak_cover": """RETURN COUNT { (:Protein)-[:IN_FAMILY]->(:Family) } AS links,
       COUNT { MATCH (p:Protein) WHERE p.split IS NULL } AS without_set""",
    "comparison": """MATCH (run:Run)-[s:SCORED]->(g:Gap)
MATCH (p:Protein {entry: g.entry})
WHERE p.split = 'validation'
RETURN g.length AS hidden, run.method AS method,
       avg(s.rmsd) AS mean_rmsd, count(s) AS regions
ORDER BY hidden, method""",
    "proteins": """MATCH (p:Protein {split: 'validation'})
RETURN p.entry AS entry
ORDER BY entry""",
    "regions": """MATCH (g:Gap {entry: $entry})-[:HIDES]->(r:Residue)
RETURN g.key AS key, g.length AS length,
       min(r.seq_id) AS first, max(r.seq_id) AS last
ORDER BY length, first""",
    "hidden": """MATCH (g:Gap {key: $gap})-[:HIDES]->(r:Residue)
RETURN r.seq_id AS residue, r.aa AS type
ORDER BY residue""",
    "neighbours": """MATCH (g:Gap {key: $gap})-[:HIDES]->(h)-[c:CONTACT]-(n)
WHERE c.seq_sep >= 5 AND NOT (g)-[:HIDES]->(n)
RETURN n.seq_id AS residue, n.aa AS type,
       round(min(c.distance), 1) AS closest
ORDER BY closest, residue""",
}

NOT_STARTED = "the interface was started without --neo4j"
_driver = None
_reason = NOT_STARTED


class Unavailable(Exception):
    """The database cannot be read. The message is shown on the page."""


def open_driver(password, uri=URI):
    """Short time limits, so that a stopped database is reported in seconds."""
    from neo4j import GraphDatabase

    return GraphDatabase.driver(uri, auth=(USER, password), connection_timeout=5,
                                connection_acquisition_timeout=10,
                                max_transaction_retry_time=3)


def use(driver, reason=NOT_STARTED):
    """Set the connection (None switches live reading off)."""
    global _driver, _reason
    _driver, _reason = driver, reason


def error_code(error):
    return getattr(error, "code", None) or type(error).__name__


def connect(password, uri=URI):
    """Connect and return a line for the console. A refused login raises
    Unavailable; a database that is not started yet is only a warning."""
    from neo4j.exceptions import (AuthError, DriverError, Neo4jError,
                                  ServiceUnavailable, SessionExpired)

    driver = open_driver(password, uri)
    try:
        driver.verify_connectivity()
    except AuthError:
        driver.close()
        raise Unavailable("login refused: check the password")
    except (ServiceUnavailable, SessionExpired):
        use(driver)
        return (f"no database answered at {uri}. Start the instance, then press "
                "'Read again' in the Database tab.")
    except (DriverError, Neo4jError) as error:
        driver.close()
        raise Unavailable(f"the database refused the connection ({error_code(error)})")
    use(driver)
    return f"Neo4j connected at {uri} (the Database tab only reads)"


def run(name, **values):
    """Send one fixed query in read mode and return plain rows."""
    if _driver is None:
        raise Unavailable(_reason)
    from neo4j import RoutingControl
    from neo4j.exceptions import (AuthError, DriverError, Neo4jError,
                                  ServiceUnavailable, SessionExpired)

    try:
        answer = _driver.execute_query(QUERIES[name], parameters_=values,
                                       routing_=RoutingControl.READ)
    except AuthError:
        # stop here: repeated wrong logins would get the account locked for a while
        use(None, "login refused: restart the interface and type the password again")
        raise Unavailable(_reason)
    except (ServiceUnavailable, SessionExpired):
        raise Unavailable(f"no database answered at {URI}: is the instance started?")
    except (DriverError, Neo4jError) as error:
        raise Unavailable(f"the database could not answer the {name} query "
                          f"({error_code(error)})")
    return [record.data() for record in answer.records]


# ---------- what the page shows, each value next to the expected one ----------
def contents(expected):
    """Stored counts against the counts computed from the files."""
    model = {"Run": expected["model"]["runs"], "SCORED": expected["model"]["scored"]}
    rows = []
    for kind in ("nodes", "relationships"):
        stored = {r["name"]: r["total"] for r in run(kind)}
        extra_names = sorted(set(stored) - set(expected[kind]), key=str)
        for name in [*expected[kind], *extra_names]:
            found, wanted = stored.get(name, 0), expected[kind].get(name, 0)
            with_model = wanted + model[name] if model.get(name) else None
            state = ("with model" if found == with_model else
                     "match" if found == wanted else "differs")
            rows.append({"kind": kind, "name": name, "stored": found,
                         "expected": wanted, "with_model": with_model, "state": state})
    return rows


def leak_check(expected):
    found = run("leaks")
    cover = run("leak_cover")[0]
    complete = (cover["links"] == expected["relationships"]["IN_FAMILY"]
                and cover["without_set"] == 0)
    state = "fail" if found else "pass" if complete else "not checked"
    return {"state": state, "found": found, **cover}


def comparison(expected):
    """Mean error per method on validation proteins, stored against the files."""
    stored = {(r["hidden"], r["method"]): r for r in run("comparison")}
    wanted = {(r["hidden"], r["method"]): r for r in expected["comparison"]}
    rows = []
    for key in sorted(set(stored) | set(wanted)):
        got, want = stored.get(key), wanted.get(key)
        if got is None:
            state = "not loaded" if key[1].startswith("egnn") else "differs"
        elif (want and got["regions"] == want["regions"]
              and abs(got["mean_rmsd"] - want["mean_rmsd"]) < 1e-6):
            state = "match"
        else:
            state = "differs"
        rows.append({"hidden": key[0], "method": key[1], "state": state,
                     "mean_rmsd": got and got["mean_rmsd"],
                     "regions": got and got["regions"],
                     "expected": want and want["mean_rmsd"]})
    return rows


def overview(expected):
    try:
        return {"connected": True, "read_at": time.strftime("%H:%M:%S"),
                "contents": contents(expected), "leak": leak_check(expected),
                "comparison": comparison(expected),
                "proteins": [r["entry"] for r in run("proteins")],
                "queries": QUERIES}
    except Unavailable as error:
        return {"connected": False, "reason": str(error)}


def regions(entry):
    return {"entry": entry, "regions": run("regions", entry=entry)}


def region(key):
    return {"key": key, "hidden": run("hidden", gap=key),
            "neighbours": run("neighbours", gap=key)}
