"""
Helper functions for calculating bootstrap p-values for network
density and centrality metrics
"""


# Design:
# Want functions which can take either
# - Network, Reaction List
# - Network, Model, Gene list
# along with a function which accepts the network, and gene/reaction lists
# and return a permuation p-value for each node in the network
# This will allow for calculating permutation p-values for density, subset closeness, and subset betweenness
# The last two will account for the inherent betweenness of the nodes, so will no longer have to remove them
#
# Want this to be an option for all density metrics, and also for the subset betweenness/closeness (maybe in wrapper instead of main function?)
#
# Also, want the option to match the permutations by degree, or number of associated reactions,
# This could be achieved generically by allowing for a sampling function to receive an iterable of sets,
# where each set share the desired value (e.g. degree) and the reaction list, it would then sample the
# appropriate number from each list and return the respective gene/reaction list
# for efficiency, would want to create an internal structure which associates a number with each set, and samples appropriately,
# then could create a generator, or an iterator which could be simply iterated through returning the permuted/matched gene or reaction set

import functools
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import cobra
import networkx as nx
import numpy as np
import pandas as pd

from metworkpy.network.neighborhoods import _create_rxn_to_gene_set_dict


class _MatchedSampleIter:
    """
    An iterator which generates samples which are matched to the input sample,
    by sampling the appropriate number from each sample class

    Parameters
    ----------
    sample_classes : iterable of set of str
        The equivalence classes of possible items, where each set represents items which
        share a property.
    input_sample : iterable of str
        The input sample to match the properties of
    iter_limit : int
        Number of iterations to complete
    replace : bool,default=False
        Whether to sample with replacement or not
    seed : int or np.random.Generator,optional
        Seed to use for the permutation to ensure consistency

    Yields
    ------
    matched_sample : list[str]
        A sample of the input sample classes matching the input_sample,
        that is with the sample number of samples from each of the sample classes
    """

    @dataclass
    class MatchedSamples:
        count: int
        samples: np.ndarray

    def __init__(
        self,
        sample_classes: Iterable[Iterable[str]],
        input_sample: Iterable[str],
        iter_limit: int = 500,
        replace: bool = False,
        seed: int | np.random.Generator | None = None,
    ):
        # Setup the random number generator which will
        # do the permutations
        if not isinstance(seed, np.random.Generator):
            seed = np.random.default_rng(seed)
        self.rng: np.random.Generator = seed
        self.replace = replace
        # Convert input_sample to set to make finding the intersections easier
        input_sample = set(input_sample)
        # Create a list of matched samples,
        # which will indicate how many samples to take from each
        # sample class
        self.matched_samples_list = []
        for c in sample_classes:
            self.matched_samples_list.append(
                self.MatchedSamples(
                    count=len(set(c) & input_sample), samples=np.array(list(c))
                )
            )
        self.iter_limit = iter_limit
        self.current_iter = 0

    def __iter__(self):
        self.current_iter = 0
        return self

    def __next__(self):
        if self.current_iter >= self.iter_limit:
            raise StopIteration
        sample = []
        for ms in self.matched_samples_list:
            sample_from_class = self.rng.choice(
                ms.samples, size=ms.count, replace=self.replace
            )
            sample += [str(s) for s in sample_from_class]
        self.current_iter += 1
        return sample


class _SamplerIter:
    """
    An iterator to generate samples of a specified size from an
    input iterator

    Parameters
    ----------
    sample_from : iterable of str
        Iterable to sample from
    sample_size : int
        Number of items to sample
    iter_limit : int
        Number of iterations to complete
    replace : bool,default=False
        Whether to sample with replacement or not
    seed : int or np.rangom.Generator,optional
        Seed to use for the samples

    Yields
    ------
    sample : list of str
        Sample from `sample_from` of the appropriate size
    """

    def __init__(
        self,
        sample_from: Iterable[str],
        sample_size: int,
        iter_limit: int = 500,
        replace: bool = False,
        seed: int | None | np.random.Generator = None,
    ):
        self.sample_from = np.array(list(sample_from))
        self.sample_size = sample_size
        self.replace = replace
        if not isinstance(seed, np.random.Generator):
            seed = np.random.default_rng(seed)
        self.rng = seed
        self.iter_limit = iter_limit
        self.current_iter = 0

    def __iter__(self):
        self.current_iter = 0
        return self

    def __next__(self):
        if self.current_iter >= self.iter_limit:
            raise StopIteration
        self.current_iter += 1
        return [
            str(s)
            for s in self.rng.choice(
                self.sample_from, size=self.sample_size, replace=self.replace
            )
        ]


def _get_degree_equivalence_classes(network: nx.Graph | nx.DiGraph) -> dict:
    degree_classes = defaultdict(set)
    for n, d in network.degree():
        degree_classes[d].add(n)
    return degree_classes


def _get_assoc_rxn_count_equivalence_classes(
    network: nx.Graph | nx.DiGraph,
    reaction_to_gene_dict: Mapping[str, set[str]],
) -> dict:
    nodes = set(network.nodes)
    rxn_count_dict = defaultdict(int)
    for reaction, gene_set in reaction_to_gene_dict.items():
        if reaction in nodes:
            for g in gene_set:
                rxn_count_dict[g] += 1

    rxn_count_classes = defaultdict(set)
    for g, count in rxn_count_dict.items():
        rxn_count_classes[count].add(g)
    return rxn_count_classes


class NodeStatisticFunction(Protocol):
    """Functions which can be used with the `_bootstrap_node_property` function"""

    def __call__(
        self, network: nx.Graph | nx.DiGraph, targets: Iterable[str], **kwargs
    ) -> dict[str, float]: ...


def _bootstrap_node_statistic(
    network: nx.Graph | nx.DiGraph,
    targets: Iterable[str],
    node_statistic: NodeStatisticFunction,
    *,
    n_samples: int = 500,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
    replace: bool = False,
    match_degree: bool = True,
    seed: int | None | np.random.Generator = None,
    **kwargs,
) -> tuple[pd.Series, pd.Series]:
    """
    Calculate the p-value for a node_statitic by bootstrapping

    Parameters
    ----------
    network : nx.Graph or nx.DiGraph
        The network to bootstrap p-values on
    targets : iterable of str
        The set of target nodes to calculate the statistic and p-value for
    node_statistic : NodeStatisticFunction
        Function which takes a network and target nodes and returns a statistic for
        each node in the network as a dict of str (node id) to float
    n_samples : int,default=500
        Number of samples to use for calculating the p-values
    alternative : 'less', 'greater', 'two-sided'
        Alternative hypotheses,

        * 'less': The p-value represents the probability of observing the
          a value equal to or lower than the sample statistic if sampling from the
          bootstrapped null distribution
        * 'greater': The p-value represents the probability of observing the
          a value equal to or greater than the sample statistic if sampling from
          the bootstrapped null distribution
        * 'two-sided': The p-value represents the probability of observing a value
          at least as extreme as the sample statistic if sampling from the
          bootstrapped null distribution

    replace : bool,default=False
        Whether to sample with replacement
    match_degree : bool,default=True
        Should the nodes in the samples used for calculating the null distribution
        have the same degree distribution as the nodes in `targets`
    seed : int or numpy Generator object, optional
        Seed to use for performing sampling from the nodes

    Returns
    -------
    sample_statistic, pvalues : tuple of pd.Series, pd.Series
        A tuple of pandas series representing the sample statistic calculated
        by node_statistic using the network and targets, and the p-values of
        the sample statistic for each node in the network
    """
    # Create the sampler which will return the node samples
    if match_degree:
        sampler = _MatchedSampleIter(
            sample_classes=_get_degree_equivalence_classes(network).values(),
            input_sample=targets,
            iter_limit=n_samples,
            replace=replace,
            seed=seed,
        )
    else:
        sampler = _SamplerIter(
            sample_from=network.nodes,
            sample_size=len(targets),  # type: ignore
            iter_limit=n_samples,
            replace=replace,
            seed=seed,
        )
    sample_statistic = pd.Series(node_statistic(network, targets))
    null_distribution = pd.DataFrame(
        np.nan,
        index=range(n_samples),
        columns=sample_statistic.index,
        dtype="float",
    )
    for iter, sample_targets in enumerate(sampler):
        null_distribution.loc[iter] = pd.Series(
            node_statistic(network, sample_targets), **kwargs
        )
    return sample_statistic, _calc_bootstrap_pvalue(
        sample_statistic=sample_statistic,
        null_distribution=null_distribution,
        alternative=alternative,
    )


class GeneStatisticFunction(Protocol):
    """Functions which can be used with the `_bootstrap_node_property` function"""

    def __call__(
        self,
        network: nx.Graph | nx.DiGraph,
        targets: Iterable[str],
        reaction_to_gene_dict: dict[str, set[str]] | None,
        **kwargs,
    ) -> dict[str, float]: ...


def _bootstrap_gene_statistic(
    gene_statistic: GeneStatisticFunction,
    network: nx.Graph | nx.DiGraph,
    targets: Iterable[str],
    model: cobra.Model | None = None,
    *,
    reaction_to_gene_set_dict: Mapping[str, set[str]] | None = None,
    direction_split: bool = False,
    essential: bool = False,
    n_samples: int = 500,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
    replace: bool = False,
    match_associated_reaction_count: bool = True,
    seed: int | None | np.random.Generator = None,
    **kwargs,
) -> tuple[pd.Series, pd.Series]:
    """
    Calculate the p-value for a gene_statitic by bootstrapping

    Parameters
    ----------
    model : cobra.Model
        The model used when creating the metabolic network, used for
        mapping reactions to genes
    network : nx.Graph or nx.DiGraph
        The network to bootstrap p-values on
    targets : iterable of str
        The set of target nodes to calculate the statistic and p-value for
    gene_statistic : GeneStatisticFunction
        Function which takes a network, a target set of genes, a
        mapping of reactions to genes, and returns a statistic for
        each node in the network as a dict of str (node id) to float
    reaction_to_gene_set_dict : dict of reaction id to sets of gene ids, optional
        Map between reaction ids and sets of gene ids. Must provide at least one of
        `model` or `reaction_to_gene_set_dict`, `reaction_to_gene_set_dict`
        takes precedence if both are provided.
    direction_split : bool, default=False
        Whether the network has had reactions split into _FORWARD and _REVERSE versions
    essential : bool,default=False
        Whether, when finding which genes are associated with the
        reaction nodes in the network, the mapping should require
        a gene to be essential for the reaction to function.
    n_samples : int,default=500
        Number of samples to use for calculating the p-values
    alternative : 'less', 'greater', 'two-sided'
        Alternative hypotheses,

        * 'less': The p-value represents the probability of observing the
          a value equal to or lower than the sample statistic if sampling from the
          bootstrapped null distribution
        * 'greater': The p-value represents the probability of observing the
          a value equal to or greater than the sample statistic if sampling from
          the bootstrapped null distribution
        * 'two-sided': The p-value represents the probability of observing a value
          at least as extreme as the sample statistic if sampling from the
          bootstrapped null distribution

    replace : bool,default=False
        Whether to sample with replacement
    match_associated_reaction_count : bool,default=True
        Should the genes in the samples used for calculating the null distribution
        have the same number of associated reactions in the network as the genes
        in `targets`
    seed : int or numpy Generator object, optional
        Seed to use for performing sampling from the nodes

    Returns
    -------
    sample_statistic, pvalues : tuple of pd.Series, pd.Series
        A tuple of pandas series representing the sample statistic calculated
        by gene_statistic using the network and targets, and the p-values of
        the sample statistic for each node in the network
    """
    # Get a dict of reaction to gene set
    reaction_to_gene_dict = _create_rxn_to_gene_set_dict(
        model=model,
        reaction_to_gene_set_dict=reaction_to_gene_set_dict,
        essential=essential,
        direction_split=direction_split,
    )
    # Create the sampler
    if match_associated_reaction_count:
        sampler = _MatchedSampleIter(
            sample_classes=_get_assoc_rxn_count_equivalence_classes(
                network=network, reaction_to_gene_dict=reaction_to_gene_dict
            ).values(),
            input_sample=targets,
            iter_limit=n_samples,
            replace=replace,
            seed=seed,
        )
    else:
        network_genes = functools.reduce(
            lambda x, y: x | y, reaction_to_gene_dict.values()
        )
        sampler = _SamplerIter(
            sample_from=network_genes,
            sample_size=len(set(targets) & network_genes),
            replace=replace,
            seed=seed,
        )
    sample_statistic = pd.Series(
        gene_statistic(
            network=network,
            targets=targets,
            reaction_to_gene_dict=reaction_to_gene_dict,
        )
    )
    null_distribution = pd.DataFrame(
        np.nan,
        index=range(n_samples),
        columns=sample_statistic.index,
        dtype="float",
    )
    for iter, sample_targets in enumerate(sampler):
        null_distribution.loc[iter] = pd.Series(
            gene_statistic(
                network,
                sample_targets,
                reaction_to_gene_dict=reaction_to_gene_dict,
            ),
            **kwargs,
        )
    return sample_statistic, _calc_bootstrap_pvalue(
        sample_statistic=sample_statistic,
        null_distribution=null_distribution,
        alternative=alternative,
    )


def _calc_bootstrap_pvalue(
    sample_statistic: pd.Series,
    null_distribution: pd.DataFrame,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
) -> pd.Series:
    eps: float = np.finfo(sample_statistic.dtype).eps * 100  # ty: ignore[no-matching-overload]
    gamma: pd.Series = (sample_statistic * eps).abs()

    prob_less: pd.Series = (
        (null_distribution <= (sample_statistic + gamma)).sum(axis=0) + 1
    ) / float(len(null_distribution) + 1)
    prob_greater: pd.Series = (
        (null_distribution >= (sample_statistic - gamma)).sum(axis=0) + 1
    ) / float(len(null_distribution) + 1)
    match alternative:
        case "less":
            return prob_less
        case "greater":
            return prob_greater
        case "two-sided":
            return 2 * np.minimum(prob_less, prob_greater)  # ty: ignore[invalid-return-type]
        case _:
            raise ValueError(
                f"Alternative must be 'less', 'greater', or 'two-sided', but received {alternative}"
            )
