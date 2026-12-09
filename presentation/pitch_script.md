# Pitch script

What if some of the world's biggest problems — from climate change, to curing diseases, to eliminating plastic waste — could all have the same solution?

A solution so incredibly small, it would be invisible to the naked eye.

This might sound impossible, but a recent breakthrough has brought us closer to that possibility.

**Proteins.**

Proteins are molecules found in every living organism — in our bodies, in animals, in plants, and even in bacteria.

They're made of smaller molecules called **amino acids**, connected together in a specific sequence.

But here's what makes proteins fascinating: depending on their sequence, they fold into complex three-dimensional shapes. And that shape determines what they can do.

Some carry oxygen through our blood. Others protect us from infections, help us digest food, or perform countless other functions essential to life.

And if we could understand these structures — and even design new ones — we could open the door to developing new treatments, fighting diseases, and potentially saving millions of lives, including through research into diseases like cancer.

That's exactly what scientists are trying to achieve with the help of AI: understanding the tiny biological machines that make life possible, and learning how to design them for our benefit.

Scientists obtain protein structures through experimental techniques such as X-ray crystallography and cryo-electron microscopy. However, these experiments don't always reveal the entire structure.

Sometimes, parts of a protein are too flexible or difficult to observe, leaving gaps in its 3D structure even when its amino-acid sequence is known.

This is where AI can help. By predicting the 3D positions of these missing parts, AI can help scientists build more complete protein structures, better understand how proteins function, study how diseases affect them, and support the development of new treatments.

But reconstructing a missing region isn't simply about looking at the amino-acid sequence. The spatial relationships between residues also matter: a residue's position is influenced by its neighbours, including residues that may be far apart in the sequence but close in 3D space.

So instead of representing a protein as just a linear chain, we can represent it as a **graph**: residues become nodes, and their relationships become edges.

And this brings us to the NoSQL part of our project: graph-oriented databases.

But before exploring how we store and work with this data, let's first understand how a protein can be represented as a graph.

So, how do we transform a protein into a graph?

First, we represent each amino-acid residue as a **node**.

Then, we create two types of relationships.

The first connects consecutive residues in the amino-acid sequence, preserving the original chain.

The second connects residues that are close to each other in 3D space, even if they are far apart in the sequence.

Now, how do we store all this information?

This is where **Neo4j** comes in.

Neo4j is a graph-oriented database that stores information as nodes, relationships, and properties.

In our project, we use it to represent proteins, their residues, their connections, and the missing regions we want to reconstruct.

Let's look at how we designed our database schema.

Our database contains five main types of nodes.

First, **Protein**, which stores information about each protein, such as its PDB identifier, experimental resolution, and length.

Each protein is connected to its **Residue** nodes through `HAS_RESIDUE`. Every residue stores its amino-acid type, sequence position, and 3D coordinates.

To represent their connections, we use two relationships: `NEXT`, which connects consecutive residues in the sequence, and `CONTACT`, which connects residues that are less than 8 angstroms apart in 3D space.

Across our 68 proteins, we have more than 11,500 residues and around 45,000 spatial contacts.

But how do we represent the missing regions?

We create **Gap** nodes connected to the hidden residues through `HIDES`. We don't delete their original information because we need the true coordinates to evaluate our predictions.

In total, we created 4,080 gaps of different lengths.

Then, we have **Run** nodes, representing reconstruction experiments. Through `SCORED`, each run is linked to the gap it evaluates, with metrics such as RMSD and spacing error. This allows us to compare different methods on exactly the same validation gaps, while keeping the final test proteins untouched.

Finally, we have **Family** nodes. Proteins belonging to the same family can have similar structures, so we group related proteins into the same training, validation, or testing split to avoid data leakage.

Now, why did we choose Neo4j?

Because our data is highly interconnected. We can easily explore relationships between residues, proteins, gaps, and experiments using Cypher, Neo4j's query language.

One important detail: Neo4j is used for storing and exploring our data, while the AI model builds its own graph directly from the coordinate files in Python. It does not read the hidden true coordinates or contacts from Neo4j.

Now that our data is organized and ready, we pass it to a Graph Neural Network, a type of AI model specifically designed to work with graph-structured data.

We won't go into the model's internal architecture, as our focus here is on how we organize and use the data.

Instead, let's look at the result.

Through our interface, we can visualize the protein structure and see how the model reconstructs the missing regions.

And that's how we combined graph-based data organization with AI to tackle the problem of protein structure reconstruction.

Through Neo4j, we can organize, explore, and query complex relationships between proteins and their residues, while the GNN uses this graph representation to reconstruct missing regions.

Thank you for your attention. We're happy to answer your questions.
