// Protein Gap Lab: queries for Neo4j. Run them one at a time.
// The expected results were computed from the project files.

// 1. What is stored?
// Expected: Residue 11519, Gap 4080, Family 172, Protein 68, Run 2 (5 after load_gnn_results.py)
MATCH (n) RETURN labels(n)[0] AS label, count(*) AS nodes ORDER BY nodes DESC;

// 2. One missing region and how each method did (use the graph view)
MATCH (run:Run)-[s:SCORED]->(g:Gap {key: '1W66:8:183'})-[h:HIDES]->(r:Residue)
RETURN run, s, g, h, r;

// 3. Which known residues surround this region?
// Expected: 18 residues, the closest are 164 ASN 4.5, 144 LYS 4.6, 143 ARG 4.8
MATCH (g:Gap {key: '1W66:8:183'})-[:HIDES]->(h)-[c:CONTACT]-(n)
WHERE c.seq_sep >= 5 AND NOT (g)-[:HIDES]->(n)
RETURN n.seq_id AS residue, n.aa AS type, round(min(c.distance), 1) AS closest
ORDER BY closest;

// 4. Is any family split between two parts?  Expected: no rows
MATCH (a:Protein)-[:IN_FAMILY]->(f:Family)<-[:IN_FAMILY]-(b:Protein)
WHERE a.split <> b.split
RETURN f.name, a.entry, b.entry;

// 5. Mean error of each method on the validation proteins
// Expected for 8 hidden: straight line 5.1, geometry repair 5.53,
// egnn-v1 seeds 2.85, 2.86, 2.83 (only after load_gnn_results.py)
MATCH (run:Run)-[s:SCORED]->(g:Gap)
MATCH (p:Protein {entry: g.entry}) WHERE p.split = 'validation'
RETURN g.length AS hidden, run.method AS method, round(avg(s.rmsd), 2) AS mean_rmsd
ORDER BY hidden, method;
