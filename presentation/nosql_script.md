# Presentation script: the NoSQL part

(Follows "Let's look at how we designed our database schema.")

Our database is built around five kinds of nodes.

First, the **protein**. Each protein is one node, with properties such as its code in the Protein Data Bank, the resolution of the experiment, and its length.

Each protein is connected to its **residue** nodes by a relationship called **HAS_RESIDUE**. A residue stores its amino-acid type, its position in the chain, and its 3D coordinates: x, y and z.

The two connections between residues are stored as **NEXT**, for consecutive residues, and **CONTACT**, for residues that are close in space.

Here, "close" means less than 8 ångströms apart, without being direct neighbours in the sequence. An ångström is one ten-billionth of a metre. Each contact also stores the distance between the two residues.

For our 68 proteins, this gives more than 11,500 residues and about 45,000 contacts.

Now, what about the missing regions?

When an experiment really misses a region, there is no true answer to compare with. So, to test our methods, we take regions that are known and hide them on purpose.

We don't delete anything. Instead, we create a **Gap** node and connect it, through **HIDES**, to the residues we hide. The true coordinates stay in the database, so we can compare every prediction with them.

We created 4,080 gaps, of 4, 8 and 12 residues.

Each method we test is stored as a **Run** node. A **SCORED** relationship connects a run to a gap and records how far its prediction was from reality. To compare methods fairly, we look at exactly the same gaps for all of them: those of our validation proteins. Our model has not been scored on the final test proteins yet.

One more node protects the fairness of our results: the **family**.

Proteins from the same family often share a similar shape. If one of them is used for training and its relative for testing, the model gets an unfair advantage. So we link proteins to their families, group relatives together, and place each whole group in training, validation or testing.

And we can check this with a single query: is any family spread across two of these sets?

*[Show on the slide, do not read aloud]*

```cypher
MATCH (a:Protein)-[:IN_FAMILY]->(f:Family)<-[:IN_FAMILY]-(b:Protein)
WHERE a.split <> b.split
RETURN f.name, a.entry, b.entry
```

The answer is no.

So why a graph database?

Because our questions are about connections. For example: which residues are far from our hidden region along the chain, but close to it in space? In Neo4j, the query reads almost like a drawing of the pattern we are looking for. In a relational database, the same question needs several joins between tables.

One point is important: our AI model does not read from Neo4j. It builds its own graph directly from the coordinate files, and it never sees the true contacts of the hidden residues. Neo4j is where we organise our data, keep track of related proteins, explore structures and analyse results.

Now let's see how the AI uses the same graph idea to fill the gaps.
