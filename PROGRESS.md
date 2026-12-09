# Protein 3D structure reconstruction with GNNs: progress

Rewritten 2026-11-27 to match the current state. Superseded decisions are listed
with dates under "Changed decisions".

## Research question
Can a graph neural network reconstruct the missing 3D coordinates of residues
when part of a protein's structure is unknown? (Not an AlphaFold reproduction.)
Given: all amino-acid identities and positions, plus coordinates outside the gap.
Predict: coordinates of the hidden residues only.

## Working rules
- Claude writes the code; the student does not (changed 2026-11-26).
- Claude still teaches: concept first, then code, then an explanation of it.
- Small steps; announce significant changes; no black boxes; explain the maths.
- Experiments: student predicts, then we run and interpret. Debug together.
- Baselines and honest evaluation. Student must be able to defend each decision.
- Report screenshots: numbered PNGs in `outputs/report_screenshots/`, no user
  names or paths; terminal images are rendered from real output.
- Do not ask again about course requirements or deadline (student, 2026-11-27).

## Two audiences
- CV: an AI project. University: a **NoSQL project** (Neo4j is a core part).

## Status
- [x] Biology basics: introduced (lesson); understanding not yet checked
- [x] Data parsing, geometry, RMSD
- [x] Masking, residue graphs, non-ML baselines
- [x] 68-protein pilot dataset, family labels, split
- [x] Neo4j loaded (as reported by student)
- [x] First GNN written, safety checks pass
- [x] Training script, smoke run, training (3 seeds), re-tests, monitor
- [ ] Evaluation on test, failure analysis
- [ ] Larger dataset
- [ ] Final visualisation

## Decisions in force
- One C-alpha point per residue.
- Gaps 4-12 residues; score hidden residues only, no re-alignment; always report
  spacing error with RMSD.
- Mask first, then build the graph. Centre on known residues only.
- Split by family group, never by gap or residue. Test used only at the end.
- Graph: sequence edges; contacts < 8 A with separation >= 2; hidden residues get
  guessed edges from the straight-line start.
- `.npz` is the source of truth, copied one way into Neo4j. Model input is built
  in Python; training/evaluation code never uses the Neo4j driver.

## Data
- RCSB search (X-ray, <= 2.0 A, single chain, 50-300 residues, 30% identity
  representatives): 23,192 entities, 4,400 representatives; 100 sampled, seed 0
  (`data/pilot_ids.txt`, 29.8 MB). certifi used for certificates.
- Filters: no missing residues inside, no chain breaks, standard residues,
  missing ENDS allowed, MSE read as MET. Kept 68, rejected 32 (29 internal
  missing, 5 other nonstandard). 11,519 residues, lengths 62-284, 50 with missing
  ends, 11 with MSE converted. `data/processed/`, `data/manifest.csv`.
- Larger set (about 3,000 downloads) once the pipeline works; judge size with a
  learning curve. Score baselines on validation/test only there.

## Split (`data/split.csv`, seed 0)
- Families: ECOD 64, Pfam 51, CATH 48, SCOP 25; none: 6WES, 8G53 (in train).
  Groups = connected components over Pfam, CATH/SCOP superfamily, ECOD H-group;
  SCOP purification-tag "Artifacts" excluded. 45 groups, largest 7.
- train 54 (36 groups), validation 7 (6), test 7 (only 3 groups). Preliminary.
- Larger dataset: use ONE classification level, or components will likely chain
  into one giant group.

## Known weak spots (audit 2026-11-27, `src/audit_data.py`, shot 31)
- Fold level (looser than the split): 5 of 7 validation proteins share a fold
  with a training protein (1WC2, 2FB6, 4F25, 5VNY, 8CDS); test 2 of 7 (2YXB,
  4MGS). 28IM has no fold label. Not regrouped; student has not chosen.
  So results do NOT show generalisation to unseen folds.
- Lab tag / cloning residues observed: train 17 proteins (55 residues),
  validation 2 (3 residues), test 0. No validation or test gap touches one.
- Assemblies checked from local files (`src/check_assembly.py`, shot 32): 60 of
  68 only monomeric; 8 have a multi-chain assembly recorded. Author-defined:
  only 1TUV (train, 2 chains) as first assembly; 3I47 (train) author monomer in
  assembly 1 but 3 chains in an author_and_software assembly. The other 6 are
  software predictions only, incl. 2FB6 (validation). Test: none. Regions
  touching an interface: train 191/3240, validation 36/420, test 0/420.
  Recommended: keep all, report 2FB6 effect separately; awaiting student.
- Secondary structure saved in `data/residue_labels.csv` (helix 4,405, strand
  3,051, other 4,063): report validation results per gap type.
- Test set too narrow; ignores bound molecules; single answer for flexible
  regions; mirror images treated alike by the model.

## Baselines
- `outputs/baseline_scores.csv`, gaps `data/gaps_pilot.csv` (start_index = array
  index). 4,080 gaps. Mean of per-protein means, line / repair (one seed):
  len 4 3.20/3.61; len 8 4.96/5.35; len 12 7.24/7.46. Spacing error line 1.54,
  1.97, 2.34; repair 0.00.
- Straight line on VALIDATION: 3.17 / 5.10 / 7.62.
- 1UBQ only: len 4 3.24/3.71, len 8 5.61/5.95, len 12 8.01/8.23.

## Neo4j (Neo4j Desktop 2.3.2, instance "protein"; driver 6.4.1)
- (Protein {entry, resolution, length, split, group})-[:HAS_RESIDUE]->(Residue
  {key "1TVQ:40" entry:index, index, seq_id, aa, x, y, z})
- NEXT; CONTACT {distance, seq_sep, cutoff} once per pair, analysis only.
- (Gap {key, length, start_index})-[:HIDES]->(Residue);
  (Run {method})-[:SCORED {rmsd, spacing_error}]->(Gap)
- (Protein)-[:IN_FAMILY]->(Family {key, source, id, name})
- Loaders (student runs, hidden password prompt): `load_neo4j.py --all`,
  `load_results.py`, `load_families.py`. Reported PASS: 11,519 Residue, 11,451
  NEXT, 45,097 CONTACT, 4,080 Gap, 32,640 HIDES, 8,160 SCORED, 172 Family,
  199 IN_FAMILY. Only the 1TVQ load was seen by Claude (screenshot).
- Role: exploration, split bookkeeping, failure analysis. Not needed for
  accuracy; do not claim it is. Failure analysis on validation only.

## GNN
- `gnn_data.py`, `gnn_model.py` (184,326 parameters), `check_gnn.py` (shot 30).
- EGNN-style in plain PyTorch, 6 layers, width 64. Starts on the straight line,
  moves only hidden points, movement layer zero-initialised. Nodes: amino acid,
  hidden flag, place in gap, gap length. Edges: RBF distance (per layer), chain
  separation, type. Graph built once (v2: rebuild between layers). Update uses
  (x_i - x_j)/(d + 1). Loss: hidden MSE + 1.0 * spacing (steps incl. anchors).
- Checks PASS: fast graph = build_graph 24/24; untrained = straight line on 420
  validation gaps; scramble hidden truth -> identical output; rotation 4.2e-06 A;
  memorises one gap (1CVZ 2.79 -> 0.11 A).
- Speed: GPU 12.5-17 steps/s at 1 region per step, CPU 4.6; 69 MB GPU memory.
  Trained 2026-11-27, see the results sections below.

## Training plan (carried out 2026-11-27)
- lambda fixed at 1. Early stop on one number fixed in advance: mean of
  per-protein mean RMSD averaged over lengths 4, 8, 12, on the fixed validation
  rows (cache the 420 inputs; every ~1,000 steps). Reload best checkpoint for the
  report; also "better than line on k of 7"; per length and per gap type.
- Random gaps 4-12 on train; seed torch and sampler; lr decay; best + periodic
  checkpoints; assert no test protein loaded.
- Background run, unbuffered, log file and curve in `outputs/` (screenshots
  32+). Write per-gap CSV per seed, no Neo4j from training. Separate loader run
  by student, Run names "egnn-v1 seed N"; limit `load_results.py` MEANS query to
  the two baselines.
- Smoke run (~300 steps + validation) first; ask before the full seed 0; then 3
  seeds, report mean and spread. If unstable, average messages in the feature
  update first.

## Training and monitor (2026-11-27)
- Student: keep all 68; start training; wants a lab-style interface (not "vibe
  coded").
- `src/train_gnn.py`: batch 8, eval every 500 steps, Adam 5e-4 -> 5e-6 cosine,
  lambda 1, keep-best on the fixed score; writes config/status/metrics/samples/
  preview/validation_scores/checkpoints/log into `outputs/runs/<run>/`;
  `--resume` restores model, optimiser, schedule, sampler. Smoke run PASS
  including stop + resume (shot 33). GPU sums not bit-exact.
- Seed 0 launched, 20,000 steps (~28 steps/s, about 13 min).
- Monitor: `src/serve_app.py` (stdlib, no torch, 127.0.0.1:8765, read only) +
  `app/` (index.html, style.css, app.js, no libraries). Start with preview
  config "protein-monitor" (added to the shared `.claude/launch.json`) or
  `python src/serve_app.py`. Shows validation only; shot 34.
- Report wording: RMSD win, not yet plausibility (always show spacing); validation also
  selected the checkpoint; split by fold from samples.json (1W66 = only labelled
  validation protein sharing no fold; 28IM unlabelled); the line is a weak bar.
- Loader changes listed there are done; repair-on-top is under "Results: three
  seeds".

## Results: seed 0 (2026-11-27, validation only, preliminary)
- Finished 20,000 steps in 11.6 min (28.8 steps/s); best checkpoint step 19,500;
  reload reproduces scores. Log shot 35, checks shot 36, monitor shot 37.
- RMSD A, model / line / geometry repair: len 4 1.99 / 3.17 / 3.59; len 8 2.85 /
  5.10 / 5.53; len 12 4.38 / 7.62 / 7.75. Better than line on 7 of 7 proteins.
- Spacing error A, model / line / repair: 0.58 / 1.46 / 0.00; 0.77 / 1.96 / 0.00;
  0.96 / 2.36 / 0.00.
- `check_trained.py` all PASS: scores 3.8e-06 A (CPU, one graph at a time);
  scrambled hidden truth gives identical inputs and output; rotation 4.1e-05 A.
  Hidden residues move 4.04 A on average from the line.
- Close contacts (< 4.0 A, non-neighbours), share of hidden residues: truth 0.9 %
  (28/420 regions), line 82.9 % (375), model 34.6 % (241). NOT yet physically
  plausible.
- By fold overlap (model/line, len 4/8/12): 1W66 (no shared fold) 2.37/3.53,
  3.11/5.17, 4.94/7.70; 28IM (no label) 1.94/3.02, 2.90/6.17, 4.82/9.21; 5
  shared-fold proteins 1.93/3.12, 2.79/4.87, 4.18/7.28.
- By type (model/line): helix 2.39/4.41, strand 2.89/5.09, other 4.23/5.86,
  mixed 3.26/6.42. Without 2FB6: mean 3.21/5.37, 6 of 6.
- Caveats: validation also chose the checkpoint; the line is a weak bar; no claim
  against loop-modelling tools; test set unopened.
- Seeds 1 and 2 running as one background job (started after the above).
  Monitor now follows a newly started run.
- Written while they train: `aggregate_seeds.py` (seed 0 reproduces the report);
  `load_gnn_results.py` (dry run OK; student runs it after all seeds);
  `load_results.py` checks narrowed to the two baselines (dry run OK, not rerun
  on the database); close-contact split in `check_trained.py` (2 apart, 3+ apart,
  with hidden, with known), syntax-checked, not yet run.
- Done after the job ended: re-tests, summary and screenshots (see "Results:
  three seeds").

## Results: three seeds (2026-11-27, validation only, preliminary)
All finished (20,000 steps, about 11-12 min each); best steps 19,500 / 18,500 /
18,000. All `check_trained.py` checks PASS for every seed (shots 36, 39, 40).
`aggregate_seeds.py` (shot 38), mean +/- std across seeds 0,1,2:
- RMSD A, model / line / repair: len 4 1.96+/-0.03 / 3.17 / 3.59; len 8
  2.85+/-0.02 / 5.10 / 5.53; len 12 4.39+/-0.02 / 7.62 / 7.75. 7 of 7 proteins
  beat the line in every seed.
- Spacing error A: model 0.57+/-0.01, 0.75+/-0.01, 0.94+/-0.03; line 1.46, 1.96,
  2.36; repair 0.00.
- 1W66 (no shared fold), model / line: 2.37+/-0.04 / 3.53; 2.93+/-0.15 / 5.17;
  5.05+/-0.12 / 7.70.
- Close contacts < 4 A, % of hidden residues, model (mean of seeds) / truth /
  line: any 32.7 / 0.9 / 82.9; 2 apart (squashed chain) 23.5 / 0.0 / 71.0; 3+
  apart AND a known residue (collision with the protein) 10.2 / 0.9 / 43.8.
  Columns overlap. Both failures: mostly squashing, plus collisions well above
  real structures, so a clash term belongs on the list too.
- Checkpoint selection effect: score at step 20,000 vs best: 3.082/3.075,
  3.069/3.059, 3.072/3.070, so keeping the best changed it by at most 0.01 A.
- Seed spread is small, but says nothing about new proteins or folds (7
  validation proteins, which also chose the checkpoints). Test set unopened.
- Neo4j: GNN scores NOT loaded yet. Student runs `python src/load_gnn_results.py`
  (dry run shot 42: 3 runs x 420; mean RMSD 3.075 / 3.059 / 3.070).
- NEXT, awaiting student: geometry repair starting from the model output (add a
  `noise` argument to `geometry_repair`, default 1.0; small value for this run;
  CPU). It uses both rules (spacing and no overlap). Later options: stronger
  spacing term, clash term, rebuilding edges between layers, longer training,
  larger dataset, ablations.

## Project interface (2026-11-27)
- Six tabs in `app/` (Overview, Explorer, Data, Results, Database, Training).
  Server `serve_app.py` + `project_data.py` + `explorer_model.py` (torch loaded
  on demand, CPU only, test proteins refused). `check_trained.py` writes
  `checks.json`, `aggregate_seeds.py` writes `outputs/seed_summary.json`.
- `check_explorer.py` PASS (shot 50): 69 predictions match saved scores, all
  refusals correct. All tabs loaded without errors; a "loading" message added
  after that test is untested. Shots 44-46 saved; 47-49 to retake after restyle.
- Student found it too simple and asked for style choices. Mockups (static,
  real 1W66 data): https://claude.ai/artifact/9EgDfj4tUrr8oyepV64eHF
  A instrument console, B molecular suite, C lab notebook, D track browser.
- Student then asked for a normal user-facing website (a rebuild was started and
  dropped), then chose **D track browser** (confirmed 2026-11-27).
- D implemented in `app/` only (style.css, index.html, explorer.js, viewer.js);
  server and model unchanged. Explorer: locus bar, light 3D view, scores beside,
  tracks (position, sequence, helix/strand, error per method, true contacts);
  click/drag tracks to choose or move the hidden stretch; pan and zoom. Other
  tabs restyled by the same CSS.
- Checked in browser: clicks, drag, pan/zoom, protein/length/seed change, keyboard
  arrows, open from Data tab, all tabs render, no new JS errors, no horizontal
  overflow at phone width. Last two viewer drawing fixes seen only in shot 51.
  `check_explorer.py` not rerun (server code unchanged).
- Fonts: mockup used Archivo Narrow and JetBrains Mono (Google Fonts); app uses
  local fallbacks. Downloading them into `app/` needs the student's approval.
- Report shots still wanted for the other tabs in the new style.

## Live Database tab (2026-11-27, approved by the student)
- `python src/serve_app.py --neo4j`: password at a hidden terminal prompt (or
  NEO4J_PASSWORD). `src/live_db.py` sends fixed queries in read mode; only the
  Database tab uses it. Model code never imports it. Without the flag the server
  behaves as before and the tab says "Not connected".
- Tab shows stored vs expected counts (tells whether the model scores are
  loaded), neighbours of a hidden region (validation proteins only; test and
  training refused), the family leak check and the method comparison.
- Also changed: Windows port sharing switched off, early page disconnects no
  longer print tracebacks, CONTACT label in the schema no longer cut off.
- Tested with a stand-in database only: `src/check_live_db.py` 21 of 21,
  headless Edge on the tab, `check_explorer.py` PASS (rerun after the change).
  The Cypher has NOT run on a real database. The student runs
  `python src/check_live_db.py --neo4j`, then the interface with `--neo4j`;
  then screenshot the live tab for the report (no user name or path visible).

## Slide clips (2026-11-27, for Canva)
- `python slides/make_gap_fill.py [--background hex]` (Playwright with installed
  Edge, imageio_ffmpeg; about 5 minutes) -> `outputs/slides/`:
  gap_fill_transparent.gif (720x540, 25 fps, 5 s, 7.5 MB, edges matted to the
  slide color), gap_fill_on_white.mp4 (1440x1080, 50 fps), gap_fill_still.png.
- 1W66 residues 184-191, seed 0: real positions after each of the 6 layers
  (RMSD 5.21, 5.17, 5.35, 5.21, 3.98, 2.87, 2.83 A), frames between rounds
  interpolated. This region is the median-difficulty 8-residue preview region.
- Canva: video transparency is not kept (developer docs), GIF is the route.
  Not uploaded to Canva (ask first). Student's slide color not yet known.
- Other clip ideas: spinning protein, amino acids joining, folding (cartoon),
  graph message passing.

## Presentation (2026-11-27, `presentation/`)
- The student wrote the opening of the talk (up to "how we designed our database
  schema"). `nosql_script.md`: the NoSQL part that follows, about 480 spoken
  words.
- `nosql_guide.tex` -> `nosql_guide.pdf` (6 pages, diagrams, Q&A). Build twice
  with MiKTeX `pdflatex --disable-installer`.
- `nosql_queries.cypher`: the five queries of the guide. Expected results were
  computed from project files; the queries have NOT been run in Neo4j. Ask the
  student to run them and screenshot the results.
- `load_gnn_results.py` still not confirmed. Until it runs, the database has no
  model runs, so Figure 2's model run and the model rows of query 5 are missing.
- Honest points kept in both texts: regions are hidden on purpose in known
  structures; the model never reads Neo4j; Neo4j is not needed for accuracy.

## Changed decisions
- 11-27 plan "one region per step, eval every ~1,000" -> batch 8, every 500.
- 11-26 Neo4j role "SIMILAR_TO by sequence identity" -> 11-27 IN_FAMILY (the
  download is already non-redundant at 30%).
- 11-26 data flows through Neo4j into the model -> 11-27 files feed the model.
- 11-27 strict filters kept 17 -> relaxed to 68.
- 11-27 lambda chosen on validation -> fixed at 1 for the pilot.

## Concepts covered (not yet checked)
Residues and backbone, 3.8 A spacing, sequence vs spatial edges, cutoff, leakage,
prediction uses sequence and surroundings, RMSD, baselines, split by family.
Open questions to ask the student: why does the untrained model equal the line?
Why split by family and not by gap?

## Learning material and early work
- `lesson/protein_lesson.html` (private artifact
  https://claude.ai/artifact/P6fRFfekB9evCNP6yZL1ZN), toy protein, no trained
  model. Chapter 6 updated 11-27 to show guessed edges like the code. Report shot
  13 predates that update.
- `data/1UBQ.pdb`; `measure_ca.py` (mean spacing 3.809 A, ends 37.06 A);
  `build_graph.py` (residues 41-48: 352 edges, leakage PASS, 31 of 70 guessed
  contacts real); `baselines.py`.

## Environment
C:\Python313: numpy, torch 2.11.0+cu126 (sees RTX 3050 6 GB), matplotlib,
biopython 1.88, neo4j 6.4.1. No torch_geometric. Ask before installing.
