"""Look up family labels on RCSB for the processed proteins and save the raw reply.

Only the four-character protein codes are sent.
"""
import json
import ssl
import urllib.request
from collections import Counter

import certifi

from load_neo4j import PROTEINS, ROOT

URL = "https://data.rcsb.org/graphql"
RAW_REPLY = ROOT / "data" / "families_raw.json"

# GraphQL: we name exactly the fields we want back.
QUERY = """
query ($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    polymer_entities {
      rcsb_polymer_entity_annotation { type annotation_id name }
      polymer_entity_instances {
        rcsb_polymer_instance_annotation {
          type annotation_id name
          annotation_lineage { id name depth }
        }
      }
    }
  }
}
"""


def main():
    ids = sorted(p.stem for p in PROTEINS.glob("*.npz"))
    body = json.dumps({"query": QUERY, "variables": {"ids": ids}}).encode()
    request = urllib.request.Request(URL, data=body,
                                     headers={"Content-Type": "application/json"})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=120, context=context) as response:
        reply = json.load(response)
    if reply.get("errors"):
        raise SystemExit(f"RCSB reported errors: {reply['errors'][:3]}")
    RAW_REPLY.write_text(json.dumps(reply, indent=1))
    entries = reply["data"]["entries"]
    print(f"asked for {len(ids)} proteins, received {len(entries)}")
    types = Counter()
    for entry in entries:
        found = set()
        for entity in entry["polymer_entities"]:
            found |= {a["type"] for a in entity["rcsb_polymer_entity_annotation"] or []}
            for instance in entity["polymer_entity_instances"]:
                found |= {a["type"] for a in
                          instance["rcsb_polymer_instance_annotation"] or []}
        types.update(found)
    print("annotation types (number of proteins that have it):")
    for name, count in types.most_common():
        print(f"  {name:24s} {count}")
    sample = entries[0]["polymer_entities"][0]
    print("sample", entries[0]["rcsb_id"], json.dumps(sample)[:1500])


if __name__ == "__main__":
    main()
