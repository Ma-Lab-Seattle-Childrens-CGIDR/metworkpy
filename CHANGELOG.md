# Changelog

<!--toc:start-->
- [Changelog](#changelog)
  - [Version DEV](#version-dev)
  - [Version 0.14.1](#version-0141)
  - [Version 0.14.0](#version-0140)
  - [Version 0.13.2](#version-0132)
  - [Version 0.13.1](#version-0131)
  - [Version 0.13.0](#version-0130)
  - [Version 0.12.0](#version-0120)
    - [References](#references)
  - [Version 0.11.0](#version-0110)
  - [Version 0.10.0](#version-0100)
  - [Version 0.9.0](#version-090)
  - [Version 0.8.0](#version-080)
  - [Version 0.7.0](#version-070)
  - [Version 0.6.0](#version-060)
  - [Version 0.5.0](#version-050)
  - [Version 0.4.1](#version-041)
  - [Version 0.4.0](#version-040)
  - [Version 0.3.0](#version-030)
  - [Version 0.2.9](#version-029)
  - [Version 0.2.8](#version-028)
  - [Version 0.2.7](#version-027)
<!--toc:end-->

## Version DEV

- metworkpy.network
  - Added option for performing permutation testing with the density and subset centrality
    methods to estimate significance of the density/centrality. This also allows for another
    option to account for the centrality of nodes in the overall network when evaluating their
    subset centrality.

## Version 0.14.1

- metworkpy.network.centrality
  - BUGFIX: Fix how betweenness centrality subset functions normalize
    betweenness in cases where there is only a single source or target, or a
    small number of sources/targets with overlaps, etc.

## Version 0.14.0

- metworkpy.network.centrality
  - BREAKING: Allow subset betweenness centrality functions to accept sources
    and targets (instead of just targets as previously). Now, the subset
    betweenness will be calculated for paths between sources and targets. To
    match the old behavior, a set of nodes can be passed to both `sources` and
    `targets` parameters.
  - BREAKING: Subset closeness centrality parameter `targets` changes to
    `sources` to reflect the fact that it is calculating inward closeness, and
    to match the naming in the betweenness functions.
- metworkpy.network.clustering
  - Add a function for performing MCL clustering: `get_mcl_clustering`

## Version 0.13.2

- metworkpy.network.density

  - Allow density functions to accept iterables instead of requiring lists
    specifically, also add an actual check that the passed target/gene_target is
    acceptable so it doesn't throw a hard to diagnose error to users.

## Version 0.13.1

- metworkpy.imat

  - Fix interaction with symengine. Previously, symengine being installed could
    cause the iMAT objective construction to fail, but this release should fix
    that issue

## Version 0.13.0

- metworkpy.network

  - Add subset closeness and betweenness as options for membership function in
    fuzzy submodule
  - Update neighborhood p-values functions in neighborhoods submodule.
    - Name updated from combine_neighborhood_pvalues->
      combine_neighborhood_gene_pvalues to reflect which neighborhoods
    - New function added (taking over previous name of
      combine_neighborhood_pvalues) which works on node p-values instead of gene
      p-values
    - Updated handling of method parameter, not it is only changed to 'stouffer'
      if weights parameter is not None (previously it was always set which
      didn't allow for using different methods when weighting wasn't required)

- metworkpy.divergence

  - BUGFIX: Make adaptive method of Kullback-Leibler divergence respect the clip
    parameter (previously just ignored)

## Version 0.12.0

- Dropping support for python 3.9
- Increasing minimum SciPy version to 1.15 for associated sparse array
  improvements
- For metabolic network creation functions, added option for removing currency
  metabolites from generated metabolic graphs, this is done by passing currency
  metabolite groups, which are tuples representing the forms of currency
  metabolites seen on two sides of an equation. For ATP, this could be (ATP,
  ADP) for ATP acting as a phosphate donor, or (ATP, (ADP,Pi)) for ATP acting as
  an energy carrier. These currency metabolites are removed when the two forms
  are found (with equal stoichiometry) on opposite sides of a reaction equation,
  but where they are not the only metabolites present.
- For metabolic network creation functions, changed 'remove_top_metabolites'
  parameter to allow for removing metabolites based on participating in above a
  specified proportion of the reactions in the metabolic model. Now an integer
  greater than 1 will maintain the previous behaviour, but a float between 0 and
  1 will remove metabolites which participate in more than that proportion of
  the models reactions.
- Added experimental `create_mass_flow_network` function based on
  "Flux-dependent graphs for metabolic networks" by Mariano Beguerisse-Díaz,
  Gabriel Bosque, Diego Oyarzún, Jesús Picó & Mauricio Barahona. This method
  should produce a similar network, but has not been fully tested yet.
- Added experimental `create_metabolite_mass_flow_network` function inspired by
  the `create_mass_flow_network` above.
- Refactor to network density/enrichment functions. Uses neighborhood map
  functions which allows for some more options in terms of the neighborhood
  finding/filtering. Now returns dicts instead of pandas Series (can convert to
  pandas Series with `pd.Series(density_result)`).
- Added parameters to the `corner_sampling` function to allow for adjusting the
  randomized objective (changing the number of randomly selected reactions,
  changing the minimum and maximum possible objective weights).
- Added parameter to the `gene_target_enrichment` to control minimum
  neighborhood size (neighborhoods smaller than this will result in NaN)
- Added parameter to the `gene_neighborhood_density` to control the minimum
  neighborhood size (neighborhoods smaller than this will result in 0.0)
- Added function for finding target node enrichment (`node_target_enrichment`),
  finds the enrichment of target node set within neighborhoods of a network.
- Added option for metabolic network construction methods to split the reaction
  nodes into a forward and reverse node, representing the two directions the
  reactions could potentially operate in. Also, added an option for pruning lone
  nodes to the `create_metabolic_network` function, which allows for removing
  all nodes which are connected to no other nodes. This can allow for removing
  either forward/reverse nodes for reactions which can only operate in one
  direction (since the node representing the other direction will not be
  connected to any other nodes).
- Added option for metabolite network creation methods to return networks as a
  long-form dataframe, that is with one column which represents the metabolite
  and another column which represents the members (either reactions or genes).
  This can optionally include a column for weights depending on the method. This
  allows for simplified interfacing to libraries which expect this format for
  describing networks, for example decouplerpy.
- Added functions for calculating load values and finding choke points in
  metabolic networks based on (1).
- Added a function (in gpr submodule) for translating between genes and
  reactions, while considering all the genes as a group instead of individually:
  `gene_group_to_reaction_list`. The function `gene_to_reaction_list` in utils
  is similar (identical in the case that the `essentiality` argument of both
  functions is False), but considers the genes individually for translation.
  This differs in situations where a single gene may not be essential for a
  reaction, but the genes being translated includes all of the genes that would
  be required for that reaction. For example, a reaction R1 with GPR: 'gene1 OR
  gene2', in `gene_to_reaction_list` with `essential=True`, this reaction would
  not be including when translating from `[g1, g2]` to a reaction list, however
  it would be included with `gene_group_to_reaction_list`.
- Updated functions in `metworkpy.network.neighborhoods` to allow for specifying
  an edge weight parameter to use as an edge weight/distance.
- Added functions for creating a subnetwork from a metabolic network by
  selecting a subset of nodes, or nodes associated with selected genes. These
  subnetworks can also optionally include paths between these selected nodes,
  and neighborhoods around the nodes.
- Updated fuzzy reaction functionality to allow for softmax scaling in
  `fuzzy_reaction_set` function in addition to minmax scaling. Modified the gene
  enrichment membership function so it uses -log10(pvalue) instead of the
  1-pvalue. This allows for more differentiation of the membership values, and
  when combined with the scaling='softmax' (which is also selected by default
  with this membership function), still provides a membership function scaled
  between 0 and 1.
- Added options to metabolite synthesis network methods to filter which genes
  and reactions are allowed to be in the network of each metabolite. This can be
  global, across all metabolites, or metabolite specific. When combined with the
  neighborhood methods, this can allow for filtering metabolite neighborhoods to
  only include reactions/genes within a certain distance of the metabolite.
- Added parameter to neighborhood map/density functions for specifying if
  reactions are split into 2 nodes for forward and reverse, or just a single
  node. This fixes the mapping from nodes to genes, so that these methods can be
  used with a network that splits reactions into 2 nodes. This option wasn't
  added to the node focused methods (where there is not gene->reaction mapping),
  since in these cases nodes are selected directly (as opposed to being selected
  by translating genes into reactions).

### References

(1) Rahman, S. A.; Schomburg, D. Observing Local and Global Properties of
Metabolic Pathways: ‘Load Points’ and ‘Choke Points’ in the Metabolic Networks.
Bioinformatics 2006, 22 (14), 1767–1774.
[https://doi.org/10.1093/bioinformatics/btl181](https://doi.org/10.1093/bioinformatics/btl181)

## Version 0.11.0

- Add parameter to metabolite consuming networks which allows for adding sinks
  to the other metabolites in the model to avoid issues with reactions being
  including in the metabolite consuming network due to them not being able to
  run due to a product not being able to be consumed, even if they are not a
  direct or indirect consumer of the metabolite of interest itself. Turned off
  by default for now, since it is not backwards compatible, but this may change
  in the future.
- BREAKING: Updated functions for network creation to allow for passing of
  arbitrary reaction weights to allow for many alternative weighting strategies.
  Also added a parameter for removing a specified number of highly connected
  reaction nodes. Added another parameter allowing for specifying the return
  type of the network adjacency matrix. Network creation now uses scipy Sparse
  arrays for adjacency matrix, so memory usage should be significantly
  reduced.Renamed parameter `tolerance` to `zero_threshold` for all network
  creation methods.
- Add parameters to network construction functions
  (`weight_by_metabolite_stoich`), to allow for selecting whether the reaction
  weights should be multiplied by the metabolite stoichiometric coefficients.
- Add parameters to network construction functions (`product_scale_fn`,
  `reactant_scale_fn`), to allow for rescaling the reaction->metabolite and
  metabolite->reaction edges prior to adjacency matrix/network construction.
- New function (`neighborhood_map`) which applies a function to the
  neighborhoods in a network in parallel.
- New function (`gene_neighborhood_map`) which applies a function to gene
  neighborhoods in a network in parallel.
- New function (`combine_neighborhood_pvalues`) which accepts a mapping between
  genes and p-values, and creates combined neighborhood p-values

## Version 0.10.0

- Added helper method for performing iMAT sampling using the corner-sampling
  approach

- Added adaptive-k method for calculating Kullback-Leibler divergence, based on
  equation (25) in Wang, Kulkarni 2009. This method can be used by passing
  `n_neighbors=None` to the kl_divergence function. Additionally, the
  kl_divergence function will accept an additional `epsilon_mult` parameter
  which allows for increasing the radius used in this method by a constant
  multiple, which seems to decrease bias (based on limited testing).

- Significant update to imat_iter, allowing for multiple methods to perform the
  iteration including

  - icut: This was the method available previously, adds integer cut constraints
    in order to stop duplicate iMAT solutions, and then optimizes the iMAT
    objective repeatedly.
  - maxdist: Similar to icut, adds an integer cut constraint but then maximizes
    the distance (in terms of differences between the iMAT binary variables)
    between the solutions (adds a constraint to ensure the iMAT objective
    remains within a configurable tolerance of the initial objective value).
  - corner: Like the previous method adds integer cut constraints, and a
    constraint to ensure the iMAT objective is within configurable tolerance of
    the initial iMAT objective, but uses a corner-sampling inspired approach for
    the objective (randomized selection of reactions and objective direction).

  Additionally, significant refactor reducing code duplication between the
  different iterators.

- Added imat_iter_essentiality and consensus_essentiality functions to the
  imat_iter submodule. These both use iterating through multiple iMAT models in
  order to determine gene essentiality. The first provides a dataframe of the
  essentiality of genes in each of the iMAT models, the second aggregates this
  to identify which genes are considered essential by a consensus of the iMAT
  models.

- Removed fastparquet optional dependency. Previously used for its append, not
  pyarrow is always used for writing parquet files (since it is required for
  pandas 3.0 anyway)

- Python version increase, added python 3.14 to allowed versions and CI pipeline

## Version 0.9.0

- Added a function for calculating the closeness centrality to a subset of nodes
- Added a function for calculating the betweenness centrality where the shortest
  paths are only between a subset of nodes.
- Updated metabolite network code to allow for gFBA weighting of edges, and
  allow for dictionary return types from the synthesis networks.
- Added dict return option to metabolite consumption network functions
- Added function for finding all the pairwise mutual information values between
  groups of columns in a dataset.
- Added function for finding the top n pairs of metabolites in the model, moved
  the get_top_n metabolites function into the network submodule.
- Added a function for calculating the betweenness centrality where only a
  subset of nodes can be sources/targets, and the network is a bipartite network
  and the nodes in one of the bipartite networks disjoint node sets are treated
  as edges.
- Added a sampling submodule with corner based sampling, and a method for
  upsampling previous samples by using samples as corners of polytopes and
  sampling their interiors
- Modified iMAT methods so that the weights of the reactions would be used as
  coefficients in the iMAT objective function

## Version 0.8.0

- Added parameter to network density/enrichment functions to allow for
  evaluating the density/enrichment for a subset of nodes (useful if working
  with the full metabolic network and you only care about the density of
  metabolites or reactions)
- Added parameter to divergence functions for clipping them to 0.0
- BUGFIX: Fixed handling of non-zero thresholds in network creation
- BREAKING: Added ability to weight graphs by pFBA results in network submodule,
  updated method parameter to network generation functions to allow for
  weighting by stoichiometry, fva, and pfba (splitting flux into pFBA and fva).
- Added a function for finding the top n metabolites (counted by number of
  reactions they are involved in) to utils module
- Added a wrapper function for calculating the divergence of reaction
  neighborhoods in the reaction network

## Version 0.7.0

- Added method for generating a gene connectivity graph to the networks
  submodule
- Added method for creating a group neighborhood graph to the networks submodule
- Added method for creating a group distance graph in the networks submodule
- Added method for performing agglomerative clustering on groups of nodes in a
  network
- Added method for creating a linkage matrix using agglomerative group
  clustering which can be used with SciPy to create a dendrogram and visualize
  the clustering results
- Changed naming of parameters/functions in the network/density submodule to
  make it more consistent between the different types of methods.
- Added a node_filter parameter to the node_target_density function to allow for
  finding the density within only a certain type of nodes (for example, finding
  the density of targeted reactions around genes). The gene_target_density
  method already inherently filters out non-reactions (since non-reactions don't
  have gene associations)
- Updated the find_dense_clusters function to allow for using
  gene_target_density as well as node_target_density.
- Added method to the networks submodule for finding the distance matrix of a
  networkx Graph/DiGraph which can be used for various clustering algorithms
  (many scikit-learn clustering methods can use precomputed distances with a
  distance matrix).
- In network submodule, updated handling of weights in bipartite projection. Now
  the functions to combine edge weights (of edges between node sets), and to
  combine weights of projected edges (when there are multiple neighbors in the
  other node set that each produce a seperate weight) are split, allowing for
  more flexibility in handling.
- Split rank entropy methods into their own separate package (gnatpy)
- Allowed for specifying a subset of metabolites in the metabolite network
  functions
- Added more documentation, and examples to the GitHub repository

## Version 0.6.0

- Updated GPR parsing to directly use the ASTs rather than reparsing the strings
  (which should bring a significant performance improvement)
- Adding essentiality parameters to several of the density functions, allowing
  users to select whether translating from reactions to genes should require
  that the genes are required for the reaction or not
- Added fuzzy module for network with methods for converting sets of genes into
  fuzzy reaction sets with configurable membership functions.
- Added method for fuzzy-intersection to fuzzy submodule. Added
  robustrankaggregpy as a dependency so that RRA can be used as an intersection
  method.
- Added methods to network construction for creating reaction and metabolic
  networks more directly
- Updated utils.translate functionality to make more direct use of cobra
  methods. Removed translations for Dataframes as they were ill-defined. Added
  parameters to all methods to allow selecting whether gene-reaction
  associations should require essentiality (i.e. a gene being required for a
  reaction to function).

## Version 0.5.0

- Updated empirical estimation method in the permutation test function to
  account for underestimation of p-values as discussed in
  [Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn](https://arxiv.org/abs/1603.05766)

## Version 0.4.1

- Fixing issues with scipy permutation test's handling of multi-dimensional
  observations
  - Created new permutation test function which handles mutli-dimensional
    observations in a way that is compatable for the mutual information and
    divergence functions to be able to calculate p-values
  - Updated mutual information and divergence functions to use this new
    permutation test function

## Version 0.4.0

- Refactored divergence array code to use joblib, and enable calculating
  p-value. Additionally, the divergence array functions in KL and JS modules can
  now take an axis argument specifying which axis to slice along.
- Refactored grouped divergence and KO divergence to allow for calculating
  significance using permutation testing. Additionally, refactored ko_divergence
  to use the grouped divergence function instead of repeating its functionality,
  with the added benefit of allowing the divergence of the different groups to
  be calculated in parallel. Reworked the API to only accept kl/js literals for
  'divergence_metric', also renamed "divergence_metric" to "divergence_type" to
  match grouped divergence function and clarify the purpose. Also, now pass
  kwargs to the underlying divergence function. Moving the keyword args passed
  to the sampler function into their own dict and a seperate parameter (though
  the common ones should still be handled in a way to make this relatively
  transparent to the user, but this is breaking).

## Version 0.3.0

- Removed deprecated path function of importlib from example submodule
- Changed network density functions to use joblib for parallel processing
- Made gene list parameter optional in KO divergence function
- Added cutoff parameter for mutual information network calculations
- Added option to calculate p-value using a permutation test for the mutual
  information function (uses scipy.permutation test)
- Added option for calculating the p-values to the mi_pairwise function as well,
  and to threshold the mi_pairwise return value using a set cutoff, a quantile
  cutoff, or a significance cutoff
- Divergence functions can now return p-values using permutations tests
- Significant refactor of the network creation API, done to simplify the code
  and try to fix some issues. Only user facing API change should be that now the
  adjacency matrix is always a pandas dataframe.

## Version 0.2.9

- Reverting breaking change in previous version, adding flag to modify behaviour
  of the KO divergence function instead.

## Version 0.2.8

- Changed Handling of Perturbed vs Unperturbed samples in KO-divergence
  functions. Now the perturbed is treated as p (the true distribution), and the
  unperturbed is treated as q (the approximating distribution).
- Added included example model (ability to easily import an example model
  without worrying about filepaths). This will be mainly used for documentation
  examples in the future.
- Changes to developement tooling (moved to tox for running tests across
  multiple versions, uv lock updates, etc.).

## Version 0.2.7

- Added method for computing enrichment in target genes in neighborhoods around
  each reaction in a reaction network (expanding on the previous density finding
  functions)
- Allowed for threshold in IMAT functinality to be exactly 0 (prevously was
  required to be greater than 0)
