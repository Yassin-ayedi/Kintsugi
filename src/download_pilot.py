"""Ask RCSB for suitable, non-redundant proteins and download a random pilot set."""
import json
import random
import ssl
import urllib.request
from pathlib import Path

import certifi

# Certificates are still verified; certifi supplies the list of trusted issuers.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
ID_LIST = ROOT / "data" / "pilot_ids.txt"
N_PILOT, SEED = 100, 0
SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"


def condition(attribute, operator, value):
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": attribute, "operator": operator, "value": value}}


def search():
    """One representative per 30%-identity cluster among the matching proteins."""
    conditions = [
        condition("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        condition("rcsb_entry_info.resolution_combined", "less_or_equal", 2.0),
        condition("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
        condition("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
        condition("rcsb_assembly_info.polymer_entity_instance_count", "equals", 1),
        condition("entity_poly.rcsb_sample_sequence_length", "range",
                  {"from": 50, "to": 300, "include_lower": True, "include_upper": True}),
    ]
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": conditions},
        "return_type": "polymer_entity",
        "request_options": {
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30},
            "group_by_return_type": "representatives",
            "paginate": {"start": 0, "rows": 10000},
        },
    }
    request = urllib.request.Request(SEARCH_URL, data=json.dumps(query).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120, context=SSL_CONTEXT) as response:
        reply = json.load(response)
    # identifiers look like "1UBQ_1": entry id, then entity number
    ids = sorted({r["identifier"].split("_")[0] for r in reply["result_set"]})
    print(f"matching entities: {reply.get('total_count')}   "
          f"cluster representatives returned: {len(ids)}")
    return ids


def main():
    if ID_LIST.exists():                       # keep the same set on every rerun
        chosen = ID_LIST.read_text().split()
    else:
        chosen = sorted(random.Random(SEED).sample(search(), N_PILOT))
        ID_LIST.write_text("\n".join(chosen) + "\n")
    RAW.mkdir(parents=True, exist_ok=True)
    failed = []
    for entry in chosen:
        if not (len(entry) == 4 and entry.isalnum()):   # never build odd file paths
            failed.append(entry)
            continue
        target = RAW / f"{entry}.cif"
        if target.exists():
            continue
        try:
            url = f"https://files.rcsb.org/download/{entry}.cif"
            with urllib.request.urlopen(url, timeout=60, context=SSL_CONTEXT) as response:
                target.write_bytes(response.read())
        except OSError as error:
            failed.append(entry)
            print("failed", entry, error)
    files = list(RAW.glob("*.cif"))
    print(f"files: {len(files)}   size: {sum(f.stat().st_size for f in files) / 1e6:.1f} MB"
          f"   failed: {len(failed)}")


if __name__ == "__main__":
    main()
