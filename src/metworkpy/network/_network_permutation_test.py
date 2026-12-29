"""
Helper functions for calculating p-values using permutation tests
for network density and centrality metrics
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
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import cobra
import networkx as nx
import numpy as np
import pandas as pd

from metworkpy.network.neighborhoods import _create_rxn_to_gene_set_dict


class _ExactMatchedSamplerSimpleIter(Iterator):
    """
    An iterator which generates samples which are matched to the input sample,
    by sampling the appropriate number from each sample class. Used when
    the input sample doesn't have weights.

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


class _ApproxMatchedSamplerSimpleIter(Iterator):
    """
    An iterator which generates samples which are approximately matched
    to the input sample (using probabilities in NumPy's random Generator
    choice function). Used when the input sample is an iterator of nodes.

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

    Notes
    -----
    If this is performed without replacement, there will be a systematic difference
    between the long run proportion of each class, and the proportion in the
    input_sample. When the number of items to sample from (i.e. the total count
    of items across all sample classes) is much larger than the size of the input sample,
    this systematic error due to sampling without replacement is small, but when they are
    similar in size it can cause significant errors in sampling. A common rule of
    thumb is that the size of the input sample should be no more than 10% of the
    size of the total number of items to sample from (i.e. the sum of the
    sizes of each sample class).
    """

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
        # Store the iter_limit, and current iteration
        self.iter_limit = iter_limit
        self.current_iter = 0

        # Create an array of nodes, and probabilities for each
        # node, the probability is calculated by first weighting
        # each node as the number of its class in the input_sample
        # divided by the number of members of the class, and then normalizing
        # the weights to sum to 1
        input_sample = set(input_sample)
        sample_weight_dict = {}
        for sc in sample_classes:
            sc = set(sc)
            weight = float(len(sc & input_sample)) / float(len(sc))
            for item in sc:
                sample_weight_dict[item] = weight
        sample_weight_series = pd.Series(sample_weight_dict, dtype="float")
        self.sample_from = sample_weight_series.index.to_numpy()
        self.sample_probs = sample_weight_series.to_numpy()
        self.sample_probs /= np.sum(self.sample_probs)

    def __iter__(self):
        self.current_iter = 0
        return self

    def __next__(self):
        if self.current_iter >= self.iter_limit:
            raise StopIteration
        return list(
            self.rng.choice(
                self.sample_from, p=self.sample_probs, replace=self.replace
            )
        )


class _ExactMatchedSamplerWeightedIter(Iterator):
    """
    An iterator which generates samples which are matched to the input sample,
    by permuting the labels within each sample class. Used when the
    input sample is a mapping of label to weight.

    Parameters
    ----------
    sample_classes : iterable of set of str
        The equivalence classes of possible items, where each set represents items which
        share a property.
    input_sample : mapping of str to float or int
        The input sample to match the properties of
    iter_limit : int
        Number of iterations to complete
    seed : int or np.random.Generator,optional
        Seed to use for the permutation to ensure consistency

    Yields
    ------
    matched_sample : mapping of str to float or int
        A permutation of the input sample, with labels permuted within
        equivalence classes
    """

    @dataclass
    class MatchedWeightedSamples:
        weights: list[float | int]
        samples: np.ndarray

    def __init__(
        self,
        sample_classes: Iterable[Iterable[str]],
        input_sample: Mapping[str, float | int],
        iter_limit: int = 500,
        seed: int | np.random.Generator | None = None,
    ):
        # Setup the random number generator which will
        # do the permutations
        if not isinstance(seed, np.random.Generator):
            seed = np.random.default_rng(seed)
        self.rng: np.random.Generator = seed
        # Handle the iteration limit
        self.iter_limit = iter_limit
        self.current_iter = 0
        # Setup the weighted matched classes
        # Each will hold a list of weights to be assigned, and a
        # set of samples which can be assigned those weights
        # Then when sampling, for each weight a random sample from
        # the samples will be taken, and assigned that weight
        # such that the equivalence classes are maintatined
        self.matched_weighted_samples_list = []
        input_sample_key_set = set(input_sample.keys())
        for c in sample_classes:
            class_set = set(c)
            # Find which keys are in this set
            keys_in_class = list(input_sample_key_set & class_set)
            class_weights = []
            for k in keys_in_class:
                class_weights.append(input_sample[k])
            self.matched_weighted_samples_list.append(
                self.MatchedWeightedSamples(
                    weights=class_weights, samples=np.array(list(class_set))
                )
            )

    def __iter__(self):
        self.current_iter = 0
        return self

    def __next__(self):
        if self.current_iter >= self.iter_limit:
            raise StopIteration
        self.current_iter += 1
        sample = {}
        for mws in self.matched_weighted_samples_list:
            sampled_keys = self.rng.choice(
                mws.samples, size=len(mws.weights), replace=False
            )
            for k, w in zip(sampled_keys, mws.weights):
                sample[k] = w
        return sample


class _SamplerSimpleIter(Iterator):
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


class _SamplerWeightedIter(Iterator):
    """
    An iterator to generate samples of a specified size from an
    input iterator

    Parameters
    ----------
    sample_from : iterable of str
        Iterable to sample from
    input_sample : mapping of str to float or int
        The input sample to permute the labels of
    iter_limit : int
        Number of iterations to complete
    seed : int or np.rangom.Generator,optional
        Seed to use for the samples

    Yields
    ------
    sample : mapping of str to float or int
        Sample from `sample_from` of the appropriate size
    """

    def __init__(
        self,
        sample_from: Iterable[str],
        input_sample: Mapping[str, float | int],
        iter_limit: int = 500,
        seed: int | None | np.random.Generator = None,
    ):
        self.weights = list(input_sample.values())
        self.labels = np.array(list(sample_from))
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
        sample_labels = self.rng.choice(
            self.labels, size=len(self.weights), replace=False
        )
        return {l: w for l, w in zip(sample_labels, self.weights)}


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
    """Functions which calculate a statistic for a set of nodes in a network"""

    def __call__(
        self, network: nx.Graph | nx.DiGraph, targets: Iterable[str], **kwargs
    ) -> dict[str, float]: ...


class WeightedNodeStatisticFunction(Protocol):
    """Functions which calculate a statistic for a weighted node set in a network"""

    def __call__(
        self,
        network: nx.Graph | nx.DiGraph,
        targets: Mapping[str, float | int],
        **kwargs,
    ) -> dict[str, float]: ...


def _node_statistic_permutation_test(
    network: nx.Graph | nx.DiGraph,
    targets: Iterable[str] | Mapping[str, float | int],
    node_statistic: NodeStatisticFunction | WeightedNodeStatisticFunction,
    *,
    n_samples: int = 500,
    sample_node_filter: Callable[[str], bool] | set[str] | None = None,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
    replace: bool = False,
    match_degree: bool = True,
    exact_match: bool = True,
    seed: int | None | np.random.Generator = None,
    **kwargs,
) -> tuple[dict, dict]:
    """
    Calculate the p-value for a node_statistic using a permutation test

    Parameters
    ----------
    network : nx.Graph or nx.DiGraph
        The network to permutation p-values on
    targets : iterable of str or mapping of str to float or int
        The set of target nodes to calculate the statistic and p-value for,
        can be weighted or unweighted,
    node_statistic : NodeStatisticFunction
        Function which takes a network and target nodes and returns a statistic for
        each node in the network as a dict of str (node id) to float
    n_samples : int,default=500
        Number of samples to use for calculating the p-values
    sample_node_filter : callable of node id->bool or set of node ids, optional
        Filter nodes in the network to consider when sampling.
        If a Callable, should take node ids as the only argument and return
        a bool, if True the node will be considered for sampling. If a set, only
        nodes in the set will be sampled from.
    alternative : 'less', 'greater', 'two-sided'
        Alternative hypotheses,

        * 'less': The p-value represents the probability of observing the
          a value equal to or lower than the sample statistic if sampling from the
          permutation null distribution
        * 'greater': The p-value represents the probability of observing the
          a value equal to or greater than the sample statistic if sampling from
          the permutation null distribution
        * 'two-sided': The p-value represents the probability of observing a value
          at least as extreme as the sample statistic if sampling from the
          permutation null distribution

    replace : bool,default=False
        Whether to sample with replacement
    match_degree : bool,default=True
        Should the nodes in the samples used for calculating the null distribution
        have the same degree distribution as the nodes in `targets`
    exact_match : bool, default=True
        Whether to use an exact match for the node degree. If True, the nodes in each
        sample will have exactly the same degree distribution as the nodes in
        the input sample (assuming match_degree is also True). If False,
        the nodes will be sampled with probabilities such that the long run
        degree distribution of nodes across samples will be approximately the same as the
        input sample. Note that if `replace` is also false, this approximate
        degree matching will have systematic error due to the sampling probabilities being
        calculated based on sampling with replacement. A common rule of thumb is that if
        the sample sample size is less than 10% of the population size (in this case the
        number of nodes in the network allowed by sample_node_filter) that the sampling
        without replacement can be assumed to approximate sampling with replacement.
    seed : int or numpy Generator object, optional
        Seed to use for performing sampling from the nodes

    Returns
    -------
    sample_statistic, pvalues : tuple of pd.Series, pd.Series
        A tuple of pandas series representing the sample statistic calculated
        by node_statistic using the network and targets, and the p-values of
        the sample statistic for each node in the network
    """
    if sample_node_filter is None:
        sample_node_filter = set(network.nodes)
    elif callable(sample_node_filter):
        sample_node_filter = set(map(sample_node_filter, network.nodes))
    # Check whether targets are weighted or not
    if isinstance(targets, Mapping):
        if not exact_match:
            raise ValueError(
                "Approximate match is only available for unweighted targets"
            )
        # Targets are weighted,
        if match_degree:
            sampler = _ExactMatchedSamplerWeightedIter(
                sample_classes=[
                    ec & sample_node_filter
                    for ec in _get_degree_equivalence_classes(network).values()
                ],
                input_sample=targets,
                iter_limit=n_samples,
                seed=seed,
            )
        else:
            sampler = _SamplerWeightedIter(
                sample_from=sample_node_filter & set(network.nodes),
                input_sample=targets,
                iter_limit=n_samples,
                seed=seed,
            )
    # Create the sampler which will return the node samples
    else:
        if match_degree and exact_match:
            sampler = _ExactMatchedSamplerSimpleIter(
                sample_classes=[
                    ec & sample_node_filter
                    for ec in _get_degree_equivalence_classes(network).values()
                ],
                input_sample=targets,
                iter_limit=n_samples,
                replace=replace,
                seed=seed,
            )
        elif match_degree and not exact_match:
            sampler = _ApproxMatchedSamplerSimpleIter(
                sample_classes=[
                    ec & sample_node_filter
                    for ec in _get_degree_equivalence_classes(network).values()
                ],
                input_sample=targets,
                iter_limit=n_samples,
                replace=replace,
                seed=seed,
            )
        else:
            sampler = _SamplerSimpleIter(
                sample_from=sample_node_filter & (network.nodes),
                sample_size=len(targets),  # type: ignore
                iter_limit=n_samples,
                replace=replace,
                seed=seed,
            )
    sample_statistic = pd.Series(node_statistic(network, targets, **kwargs))  # ty: ignore[invalid-argument-type]
    null_distribution = pd.DataFrame(
        np.nan,
        index=range(n_samples),
        columns=sample_statistic.index,
        dtype="float",
    )
    for iter, sample_targets in enumerate(sampler):
        null_distribution.loc[iter] = pd.Series(
            node_statistic(network, sample_targets, **kwargs)
        )
    return sample_statistic.to_dict(), _calculate_permuation_pvalue(
        sample_statistic=sample_statistic,
        null_distribution=null_distribution,
        alternative=alternative,
    ).to_dict()


class GeneStatisticFunction(Protocol):
    """Functions which calculate a statistic for a set of genes in a network"""

    def __call__(
        self,
        network: nx.Graph | nx.DiGraph,
        targets: Iterable[str],
        reaction_to_gene_dict: dict[str, set[str]],
        **kwargs,
    ) -> dict[str, float]: ...


class WeightedGeneStatisticFunction(Protocol):
    """Functions which calculate a statistic for a weighted set of genes in a network"""

    def __call__(
        self,
        network: nx.Graph | nx.DiGraph,
        targets: Mapping[str, float | int],
        reaction_to_gene_dict: dict[str, set[str]],
        **kwargs,
    ) -> dict[str, float]: ...


def _gene_statistic_permutation_test(
    gene_statistic: GeneStatisticFunction | WeightedGeneStatisticFunction,
    network: nx.Graph | nx.DiGraph,
    targets: Iterable[str] | Mapping[str, float | int],
    model: cobra.Model | None = None,
    *,
    reaction_to_gene_set_dict: Mapping[str, set[str]] | None = None,
    direction_split: bool = False,
    essential: bool = False,
    n_samples: int = 500,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
    replace: bool = False,
    match_associated_reaction_count: bool = True,
    exact_match: bool = True,
    seed: int | None | np.random.Generator = None,
    **kwargs,
) -> tuple[dict, dict]:
    """
    Calculate the p-value for a gene_statistic using a permutation test

    Parameters
    ----------
    model : cobra.Model
        The model used when creating the metabolic network, used for
        mapping reactions to genes
    network : nx.Graph or nx.DiGraph
        The network to calculate permutation p-values on
    targets : iterable of str or mapping of str to float or int
        The set of target genes to calculate the statistic and p-value for,
        can be unweighted (an iterable of gene ids) or weighted (a mapping
        of gene id to weight)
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
          permutation null distribution
        * 'greater': The p-value represents the probability of observing the
          a value equal to or greater than the sample statistic if sampling from
          the permutation null distribution
        * 'two-sided': The p-value represents the probability of observing a value
          at least as extreme as the sample statistic if sampling from the
          permutation null distribution

    replace : bool,default=False
        Whether to sample with replacement
    match_associated_reaction_count : bool,default=True
        Should the genes in the samples used for calculating the null distribution
        have the same number of associated reactions in the network as the genes
        in `targets`
    exact_match : bool,default=True
        Whether to use an exact match for the associated reaction count. If True,
        the nodes in each sample will have exactly the same associated reaction count
        distribution as the nodes in the input sample (assuming match_associated_reaction_count
        is also True). If False, the genes will be sampled with probabilities such that the
        long run distribution of associated reaction counts of the genes across samples will
        be approximately the same as the input sample. Note that this approximate
        associated reaction count  matching will have systematic error due to the
        probabilities for sampling being calculated based on sampling with replacement.
        A common rule of thumb is that if the sample sample size is less than 10% of the
        population size (in this case the number of genes associated with reactions in the
        network) that the sampling without replacement can be assumed to approximate
        sampling with replacement.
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
    # Check whether targets are weighted or not
    if isinstance(targets, Mapping):
        if not exact_match:
            raise ValueError(
                "Approximate match is only available for unweighted targets"
            )
        # Targets are weighted
        if match_associated_reaction_count:
            sampler = _ExactMatchedSamplerWeightedIter(
                sample_classes=_get_assoc_rxn_count_equivalence_classes(
                    network=network,
                    reaction_to_gene_dict=reaction_to_gene_dict,
                ).values(),
                input_sample=targets,
                iter_limit=n_samples,
                seed=seed,
            )
        else:
            network_genes = functools.reduce(
                lambda x, y: x | y,
                reaction_to_gene_dict.values(),
            )
            sampler = _SamplerWeightedIter(
                sample_from=network_genes,
                input_sample=targets,
                iter_limit=n_samples,
                seed=seed,
            )
    else:
        # Create the sampler
        if match_associated_reaction_count and exact_match:
            sampler = _ExactMatchedSamplerSimpleIter(
                sample_classes=_get_assoc_rxn_count_equivalence_classes(
                    network=network,
                    reaction_to_gene_dict=reaction_to_gene_dict,
                ).values(),
                input_sample=targets,
                iter_limit=n_samples,
                replace=replace,
                seed=seed,
            )
        elif match_associated_reaction_count and not exact_match:
            sampler = _ApproxMatchedSamplerSimpleIter(
                sample_classes=_get_assoc_rxn_count_equivalence_classes(
                    network=network,
                    reaction_to_gene_dict=reaction_to_gene_dict,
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
            sampler = _SamplerSimpleIter(
                sample_from=network_genes,
                sample_size=len(set(targets) & network_genes),
                replace=replace,
                iter_limit=n_samples,
                seed=seed,
            )
    sample_statistic = pd.Series(
        gene_statistic(
            network=network,
            targets=targets,
            reaction_to_gene_dict=reaction_to_gene_dict,
            **kwargs,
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
                **kwargs,
            ),
        )
    return sample_statistic.to_dict(), _calculate_permuation_pvalue(
        sample_statistic=sample_statistic,
        null_distribution=null_distribution,
        alternative=alternative,
    ).to_dict()


def _calculate_permuation_pvalue(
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
