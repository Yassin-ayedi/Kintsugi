# Kintsugi

*Kintsugi is the Japanese art of repairing broken pottery with gold. This project repairs broken protein structures.*

**Rebuilding missing pieces of protein 3D structures with a graph neural network, with the data organised in a Neo4j graph database.**

Experiments sometimes leave gaps in a protein's 3D structure. This project hides 4 to 12 residues in proteins whose structure is known, then asks a graph neural network to predict where the hidden residues should be. A Neo4j graph database stores the proteins, their residues, the hidden regions, the scores and the protein families, so they can be explored and checked with Cypher queries.

> Results are on **validation proteins only** and are preliminary. The test set has not been opened yet.

![The Explorer tab](docs/images/explorer.png)

[![Live demo](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/yAissin/kintsugi) [![Model](https://img.shields.io/badge/weights-Hugging%20Face-blue)](https://huggingface.co/yAissin/kintsugi)

**Try it online, no install:** <https://huggingface.co/spaces/yAissin/kintsugi> · **Weights:** <https://huggingface.co/yAissin/kintsugi>

## Contents

- [What it does](#what-it-does)
- [The interface](#the-interface)
- [Try it online](#try-it-online)
- [Run it](#run-it)
- [Use the model](#use-the-model)
- [The graph database](#the-graph-database)
- [Rebuild everything from scratch](#rebuild-everything-from-scratch)
- [Results so far](#results-so-far)
- [Project layout](#project-layout)
- [Limits](#limits)

## What it does

```
Protein Data Bank ─> 100 files ─> 68 clean proteins ─> .npz coordinate files
                                                          │
                     ┌────────────────────────────────────┤
                     ▼                                    ▼
          hide a region, build a graph,           copy into Neo4j
          let the GNN predict it                  (explore, check, query)
                     │                                    ▲
                     └──────── scores ────────────────────┘
```

- **One point per residue:** the central carbon atom (Cα).
- **Graph:** each residue is a node. `NEXT` links neighbours in the chain; `CONTACT` links residues closer than 8 Å.
- **Model:** a small equivariant graph neural network (EGNN style, 6 layers, 184,326 parameters). It moves the hidden residues from a straight-line starting guess.
- **Fair split:** proteins that share a family go together into training, validation or test (54 / 7 / 7).
- **Compared with two simple methods:** a straight line between the known ends, and a geometry repair of that line.

## The interface

A local web page with six tabs: Overview, Explorer, Data, Results, Database and Training.

**Explorer:** pick a validation protein and a stretch to hide, and the model rebuilds it live on the processor. It shows the true positions, the model and both simple methods, with their errors.

**Database:** the Neo4j design, what it contains and, when connected, live answers from the database.

![The Database tab](docs/images/database.png)

**Training:** the training curves, the checkpoint that was kept and sample predictions for each of the three training runs.

![The Training tab](docs/images/training.png)

## Try it online

| | Link |
|---|---|
| **Demo** (the Explorer page) | <https://huggingface.co/spaces/yAissin/kintsugi> |
| **Model weights** (3 checkpoints and a model card) | <https://huggingface.co/yAissin/kintsugi> |

Pick one of the 7 validation proteins, drag the hidden region (4 to 12 residues), choose one of the three trained models, and compare the model with the two simple methods.

The online demo is a static page: it shows **answers precomputed by the real model**, because a free Hugging Face account cannot run a Python server. It covers validation proteins only and has no database tab. For anything else (new regions, retraining, Neo4j), run the full interface below. The page is rebuilt with `python src/build_static_demo.py`.

## Run it

**Requirements:** Python 3.11 or newer (developed with 3.13). Neo4j Desktop is only needed for the database part.

```powershell
python -m pip install -r requirements.txt
```

**Start the interface** from the project folder:

```powershell
python src/serve_app.py
```

Open <http://127.0.0.1:8765>. Keep the terminal open while you use it.

**With the live database** (start the `protein` instance in Neo4j Desktop first):

```powershell
python src/serve_app.py --neo4j
```

It asks for the Neo4j password at a hidden prompt. Only the Database tab uses it.

The interface listens on this computer only and never changes the runs or the database.

## Use the model

**Online or in the interface:** open the **Explorer** (the [online demo](#try-it-online) has only this page), choose a protein, a start position, a length (4, 8 or 12) and one of the three trained models. Drag along the sequence track to move the hidden region. Test proteins are refused on purpose.

**Retrain it:**

```powershell
python src/train_gnn.py --seed 0 --steps 20000
```

The three saved runs used seeds 0, 1 and 2 with 20,000 steps. Output goes to `outputs/runs/<run>/`. Training never loads the test proteins.

**Re-check a trained model:**

```powershell
python src/check_trained.py egnn-v1_seed0
```

This recomputes every validation score, checks that scrambling the hidden true positions changes nothing (no leakage), and checks that rotating the input rotates the output.

**Compare the three runs with the simple methods:**

```powershell
python src/aggregate_seeds.py
```

## The graph database

Neo4j holds five kinds of nodes and six kinds of relationships:

```
(Protein)-[:IN_FAMILY]->(Family)
(Protein)-[:HAS_RESIDUE]->(Residue)-[:NEXT]->(Residue)
                          (Residue)-[:CONTACT {distance}]-(Residue)
(Run)-[:SCORED {rmsd}]->(Gap)-[:HIDES]->(Residue)
```

| Nodes | Count | Relationships | Count |
|---|---:|---|---:|
| Residue | 11,519 | CONTACT | 45,097 |
| Gap | 4,080 | HIDES | 32,640 |
| Family | 172 | HAS_RESIDUE | 11,519 |
| Protein | 68 | NEXT | 11,451 |
| Run | 5 | SCORED | 9,420 |
| | | IN_FAMILY | 199 |

The model **does not read Neo4j**. It builds its own graph in Python from the coordinate files after the hidden positions are erased, so the true contacts stored in the database cannot leak into it.

**Load the database** (Neo4j instance running; each script asks for the password):

```powershell
python src/load_neo4j.py --all
python src/load_results.py
python src/load_families.py
python src/load_gnn_results.py
python src/check_live_db.py --neo4j
```

Each loader uses `UNWIND` and `MERGE`, so it is safe to run again, and ends by comparing the stored counts with the files. Add `--dry-run` to see what would be sent without touching the database.

**Example queries** are in [`presentation/nosql_queries.cypher`](presentation/nosql_queries.cypher). For instance, the residues that surround one hidden region:

```cypher
MATCH (g:Gap {key: '1W66:8:183'})-[:HIDES]->(h)-[c:CONTACT]-(n)
WHERE c.seq_sep >= 5 AND NOT (g)-[:HIDES]->(n)
RETURN n.seq_id AS residue, n.aa AS type, round(min(c.distance), 1) AS closest
ORDER BY closest;
```

A beginner's guide to the database, with drawings, is in [`presentation/nosql_guide.pdf`](presentation/nosql_guide.pdf).

## Rebuild everything from scratch

The data files are already included, so you only need this to start over.

```powershell
python src/download_pilot.py        # 100 structures from the Protein Data Bank
python src/prepare_dataset.py       # filter: 68 kept, reasons saved in data/manifest.csv
python src/fetch_families.py        # family labels from RCSB
python src/group_families.py        # group related proteins
python src/make_split.py            # 54 / 7 / 7 split by family group
python src/evaluate_baselines.py    # score the two simple methods
python src/check_gnn.py             # safety checks before training
python src/train_gnn.py --seed 0 --steps 20000
```

Downloading contacts RCSB and sends only four-character protein codes. Redoing the split changes which proteins are used for validation and test.

## Results so far

Average error of the hidden residues on the 7 validation proteins (420 regions), in Å. Lower is better. The model value is the mean of three training runs.

| Hidden residues | Straight line | Geometry repair | Graph model |
|---:|---:|---:|---:|
| 4 | 3.17 | 3.59 | **1.96** |
| 8 | 5.10 | 5.53 | **2.85** |
| 12 | 7.62 | 7.75 | **4.39** |

The model beats both simple methods at every length, but its chains are not yet fully realistic: some hidden residues end up too close to each other.

## Project layout

```
app/            the interface (HTML, CSS, JavaScript)
src/            all Python scripts
data/           downloaded files, clean coordinates, families, split
outputs/runs/   the three trained models, their logs and scores
presentation/   Neo4j guide (PDF), queries, scripts
lesson/         an interactive page on the biology behind the problem
docs/images/    screenshots for this README
```

## Limits

- Small dataset: 68 proteins, 7 for validation.
- The test proteins are kept locked until the final evaluation.
- No family label is shared between the parts, but 5 of the 7 validation proteins have a broadly similar 3D shape to some training protein.
- The simple straight-line method is an easy target; established loop-modelling tools were not compared.
