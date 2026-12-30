"""
Module for finding the density of targets on a graph.
"""

# Standard Library Imports
from __future__ import annotations

import functools
import operator
from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import (
    Literal,
    cast,
)
from warnings import warn

# External Imports
import cobra
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from metworkpy.network._network_permutation_test import (
    _gene_statistic_permutation_test,
    _node_statistic_permutation_test,
)

# Local Imports
from metworkpy.network.neighborhoods import (
    NodeType,
    _create_filter_set,
    _create_rxn_to_gene_set_dict,
    gene_neighborhood_map,
    neighborhood_map,
)

# region Main Functions

DEFAULT_RADIUS = 2


def node_target_density(
    network: nx.Graph | nx.DiGraph,
    targets: Iterable[Hashable] | Mapping[Hashable, float | int] | pd.Series,
    *,
    radius: int = DEFAULT_RADIUS,
    nodes: Iterable[NodeType] | None = None,
    calculate_pvalue: bool = False,
    n_samples: int = 500,
    sample_node_filter: Callable[[NodeType], bool]
    | set[NodeType]
    | None = None,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
    match_degree: bool = True,
    seed: int | None | np.random.Generator = None,
    node_filter: Callable[[NodeType], bool] | set[NodeType] | None = None,
    weight: str | None = None,
    include_node: bool = True,
    min_neighborhood: int = 1,
    processes: int | None = None,
) -> (
    dict[NodeType, float] | tuple[dict[NodeType, float], dict[NodeType, float]]
):
    """
    Find the target density for different nodes in the graph. See note for
    details.

    Parameters
    ----------
    network : nx.DiGraph or nx.Graph
        Networkx network (directed or undirected) to find the target
        density of.
    targets : iterable or dict or pd.Series
        Targets to find density of. Can be an iterable of nodes in the network
        where are targeted nodes will be treated equally, or a dict or
        Series keyed by nodes in the network which can specify a target
        weight (such as multiple targets for a single node). If a dict or
        Series, values should be ints or floats.
    radius : int, default=2
        Radius to use for finding density. Specifies how far out from a
        given node targets are counted towards density. A radius of 0
        only counts the single node, and so will just return the
        `targets` values back unchanged. Default value of 2.
    nodes : iterable of hashable, optional
        Subset of nodes to find the density for, if not provided defaults
        to all of the nodes in the network
    calculate_pvalue : bool,default=False
        Whether to use a label permutation test to approximate the
        significance of the density statistics for each node. If True,
        `n_samples` number of random node samples of the same size as targets
        will be taken, and the density calculated using these samples
        will be used to approximate a null distribution for the density statistic,
        and this null distirbution will be used to calculate a p-value for each
        node's density.
    n_samples : int,default=500
        Number of samples to use for estimating the significance of the density
        (ignored unless `calculate_pvalue` is True).
    alternative : 'less', 'greater', 'two-sided'
        Alternative hypotheses when calculating p-value (ignored unless
        `calculate_pvalue` is True):

        * 'less': The p-value represents the probability of observing the
          a value equal to or lower than the sample statistic if sampling from the
          permutation null distribution
        * 'greater': The p-value represents the probability of observing the
          a value equal to or greater than the sample statistic if sampling from
          the permutation null distribution
        * 'two-sided': The p-value represents the probability of observing a value
          at least as extreme as the sample statistic if sampling from the
          permutation null distribution

    match_degree : bool,default=True
        When performing the label permuation test, should the nodes in the
        samples used for calculating the null distribution
        have the same degree distribution as the nodes in `targets`
       (ignored unless `calculate_pvalue` is True)
    seed : int or numpy Generator object, optional
        Seed to use for sampling from the nodes when performing the
        label permutation test
    node_filter : callable of node id->bool or set of node ids, optional
        Filter nodes in the network to consider when finding neighborhoods.
        If a Callable, should take node ids as the only argument and return
        a bool, if True the node will be considered in neighborhoods,
        if False it will not be. If a set, only nodes in the set will be included
        in neighborhoods.
    weight : str, optional
        If provided indicates the edge parameter to be used as weights
        when finding distances from a central node to
        define a neighborhood. If None, all edges are treated as having a
        weight of 1.
    include_node : bool, default=True
        Whether to include the central node in a neighborhood
    min_neighborhood : int, default=1
        The minimum size of a neighborhood to calculate density for,
        any neighborhoods smaller than this size will result in a density
        of 0.
    processes : int, optional
        Number of processes to use for finding the density

    Returns
    -------
    dict of node id to density
        The target density for the nodes in the network

    Notes
    -----
    For each node in a network, neighboring nodes up to a distance of `radius`
    away are checked for targets. The total number of targets, or the sum of the
    targets found (in the case of dict or Series input) divided by the number of nodes
    within that radius is the density for a particular node.

    If `calculate_pvalue` is True, a label permutation test is used to estimate a
    p-value for the density statistic. A random sample of the nodes is taken
    `n_samples` numbers of times, and each sample is used as the `targets`
    to calculate the density for the other nodes in the network. These
    densities are used to create an approximate null distribution for the density
    at each node (each node has a seperate null distribution so that
    the topology of the node is reflected in the estimated p-value). Using
    these null distributions, a p-value is calcualted for the density at each node in
    the network.
    """
    # NOTE: Currently the parallelism is handled within the
    # internal _node_target_density function, and is used to split
    # the neighborhoods up to find the density. It might be more
    # efficient when calculating the p-value to move the multiprocessing
    # to performing the sampling/null distribution calculations instead
    if isinstance(targets, pd.Series):
        targets = targets.to_dict()
    elif isinstance(targets, dict):
        pass  # Just pass through as is
    else:
        try:
            targets = {k: 1 for k in targets}
        except TypeError:
            raise TypeError(
                f"`targets` should be a pandas Series, dict, or iterable but received a {type(targets)}"
            )
    assert isinstance(targets, dict), (
        f"Targets must be a dict, but received: {type(targets)}"
    )

    def _node_target_density(
        network: nx.Graph | nx.DiGraph,
        targets: Mapping[Hashable, float | int],
        *,
        radius: int = DEFAULT_RADIUS,
        nodes: Iterable[NodeType] | None = None,
        node_filter: Callable[[NodeType], bool] | set[NodeType] | None = None,
        weight: str | None = None,
        include_node: bool = True,
        min_neighborhood: int = 1,
        processes: int | None = None,
    ) -> dict[NodeType, float]:

        def _get_density(node_ids: set[NodeType]):
            if len(node_ids) < min_neighborhood:
                return 0.0
            return float(
                sum(cast(dict, targets).get(n, 0.0) for n in node_ids)
            ) / len(node_ids)

        return neighborhood_map(
            _get_density,
            network=network,
            radius=radius,
            nodes=nodes,
            node_filter=node_filter,
            weight=weight,
            include_node=include_node,
            processes=processes,
        )

    if not calculate_pvalue:
        return _node_target_density(
            network=network,
            targets=targets,  # ty: ignore[invalid-argument-type]
            radius=radius,
            nodes=nodes,
            node_filter=node_filter,
            weight=weight,
            include_node=include_node,
            min_neighborhood=min_neighborhood,
            processes=processes,
        )
    # TODO: Fix the typing issues here, the function works but
    # the types are weird because the inconsistent use of Hashable/str/NodeType
    density, pvalues = _node_statistic_permutation_test(
        network=network,
        targets=targets,  # ty: ignore[invalid-argument-type]
        node_statistic=_node_target_density,  # ty: ignore[invalid-argument-type]
        n_samples=n_samples,
        sample_node_filter=sample_node_filter,  # ty: ignore[invalid-argument-type]
        alternative=alternative,
        replace=False,
        match_degree=match_degree,
        seed=seed,
        # **Kwargs passed through to _node_target_density
        radius=radius,
        nodes=nodes,
        node_filter=node_filter,
        weight=weight,
        include_node=include_node,
        min_neighborhood=min_neighborhood,
        processes=processes,
    )
    return density, pvalues


def node_target_enrichment(
    network: nx.Graph | nx.DiGraph,
    targets: Iterable[NodeType],
    radius: int = DEFAULT_RADIUS,
    nodes: Iterable[NodeType] | None = None,
    *,
    node_filter: Callable[[NodeType], bool] | set[NodeType] | None = None,
    weight: str | None = None,
    include_node: bool = True,
    min_neighborhood: int = 1,
    metric: Literal["odds-ratio", "p-value"] = "p-value",
    alternative: Literal["two-sided", "less", "greater"] = "greater",
    processes: int | None = None,
    **kwargs,
):
    """
    Determine the enrichment of node targets in the neighborhood of a node
    within a network

    Parameters
    ----------
    network : nx.DiGraph | nx.Graph
        Networkx network (directed or undirected) to find the target
        density of.
    node_targets : Iterable of node ids
        Targeted nodes to find the neighborhood enrichment for. Result
        will be the enrichment in these targeted nodes in a neighborhood
        of each node in the network
    radius : int, default=2
        Radius to use for finding enrichment. Specifies how far out from a
        given node targets are counted towards density. A radius of 0
        only counts the single node. Default value of 2.
    nodes : iterable of hashable, optional
        Subset of nodes to find the enrichment for, if not provided defaults
        to all of the nodes in the network
    node_filter : callable of node id->bool or set of node ids, optional
        Filter nodes in the network to consider when finding neighborhoods.
        If a Callable, should take node ids as the only argument and return
        a bool, if True the node will be considered in neighborhoods,
        if False it will not be. If a set, only nodes in the set will be included
        in neighborhoods.
    weight : str, optional
        If provided indicates the edge parameter to be used as weights
        when finding distances from a central node to
        define a neighborhood. If None, all edges are treated as having a weight of 1.
    include_node : bool, default=True
        Whether to include the central node in a neighborhood
    min_neighborhood : int, default=1
        The minimum size of a node neighborhood to calculate enrichment for,
        any neighborhoods smaller than this size will result in a p-value/odds-ratio
        of NaN
    metric : "odds-ratio" or "p-value", default="p-value"
        The enrichment metric to return in the Series, either the odds-ratio
        or the p-value (default) of the Fisher's exact test used to
        evaluate enrichment
    alternative : "two-sided", "less", or "greater", default="greater"
        The alternative hypothesis for the Fisher's exact test used to
        evaluate the enrichment
    processes : int, optional
        Number of processes to use
    kwargs
        Keyword arguments are passed to SciPy's
        `stats.fisher_exact <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fisher_exact.html>`_
        for performing the enrichment test.

    Returns
    -------
    target_enrichment : dict of node id to enrichment value
        Dict with keys corresponding to nodes in the network,
        and values corresponding to either the odds-ratio or the
        p-value (depending on the `value` of `metric`)
    """
    node_targets = set(targets)

    # Get the filter set
    filter_set = _create_filter_set(network=network, node_filter=node_filter)

    # Find the community nodes set (possible backgorund)
    background_nodes: set[NodeType] = set(network.nodes) - filter_set
    node_targets &= background_nodes

    if len(node_targets) < 1:
        warn(
            "No targeted nodes in metabolic network, p-values all 1.0, odds-ratios all 0.0"
        )
        if nodes is None:
            nodes = network.nodes
        match metric:
            case "p-value":
                return {n: 1.0 for n in nodes}
            case "odds-ratio":
                return {n: 0.0 for n in nodes}
            case m:
                raise ValueError(
                    f"Expected either 'p-value' or 'odds-ratio' for metric, received: {m}"
                )
    total_node_count = len(background_nodes)

    def _get_enrichment(neighborhood_nodes: set[NodeType]):
        if len(neighborhood_nodes) < min_neighborhood:
            match metric:
                case "p-value":
                    return np.nan
                case "odds-ratio":
                    return np.nan
                case m:
                    raise ValueError(
                        f"Excpected 'p-value' or 'statistic' for metric, received {m}"
                    )

        fisher_res = stats.fisher_exact(
            [
                [
                    len(neighborhood_nodes & node_targets),
                    len(neighborhood_nodes - node_targets),
                ],
                [
                    len(node_targets - neighborhood_nodes),
                    total_node_count - len(neighborhood_nodes | node_targets),
                ],
            ],
            alternative=alternative,
            **kwargs,
        )
        match metric:
            case "p-value":
                return fisher_res.pvalue
            case "odds-ratio":
                return fisher_res.statistic
            case m:
                raise ValueError(
                    f"Excpected 'p-value' or 'statistic' for metric, received {m}"
                )

    return neighborhood_map(
        _get_enrichment,
        network=network,
        radius=radius,
        nodes=nodes,
        node_filter=node_filter,
        weight=weight,
        include_node=include_node,
        processes=processes,
    )


def gene_target_density(
    metabolic_network: nx.Graph | nx.DiGraph,
    gene_targets: pd.Series | Iterable[str] | Mapping[str, float],
    metabolic_model: cobra.Model | None = None,
    *,
    calculate_pvalue: bool = False,
    n_samples: int = 500,
    reaction_to_gene_set_dict: Mapping[NodeType, set[str]] | None = None,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
    match_number_associated_reactions: bool = True,
    seed: int | None | np.random.Generator = None,
    direction_split: bool = False,
    radius: int = DEFAULT_RADIUS,
    essential: bool = False,
    nodes: Iterable[NodeType] | None = None,
    node_filter: Callable[[NodeType], bool] | set[NodeType] | None = None,
    weight: str | None = None,
    include_node: bool = True,
    min_neighborhood: int = 1,
    processes: int | None = None,
) -> (
    dict[NodeType, float] | tuple[dict[NodeType, float], dict[NodeType, float]]
):
    """
    Determine the density of gene targets in the neighborhood of a nodes
    within a metabolic network

    Parameters
    ----------
    metabolic_network : nx.Graph or nx.DiGraph
        Metabolic network in the form of a reaction network, can be
        directed or undirected, but directed graphs will be converted
        to undirected.
    gene_targets : pd.Series or iterable or dict
        Targets/counts of targets for genes associated with reactions in the
        metabolic network. If an iterable each value should be a gene id, and will
        have equal weight. If a dict, should be keyed by gene id, with values
        corresponding to weight. If a pd.Series, should be indexed by gene id,
        with values corresponding to weight.
    metabolic_model : cobra.Model, optional
        Metabolic model from which the metabolic network was constructed
    calculate_pvalue : bool,default=False
        Whether to use a label permutation test to approximate the
        significance of the density statistics for each node. If True,
        `n_samples` number of random gene samples of the same size as targets
        will be taken, and the density calculated using these samples
        will be used to approximate a null distribution for the density statistic,
        and this null distirbution will be used to calculate a p-value for each
        node's density.
    n_samples : int,default=500
        Number of samples to use for estimating the significance of the density
        (ignored unless `calculate_pvalue` is True).
    alternative : 'less', 'greater', 'two-sided'
        Alternative hypotheses when calculating p-value (ignored unless
        `calculate_pvalue` is True):

        * 'less': The p-value represents the probability of observing the
          a value equal to or lower than the sample statistic if sampling from the
          permutation null distribution
        * 'greater': The p-value represents the probability of observing the
          a value equal to or greater than the sample statistic if sampling from
          the permutation null distribution
        * 'two-sided': The p-value represents the probability of observing a value
          at least as extreme as the sample statistic if sampling from the
          permutation null distribution

    match_degree : bool,default=True
        When performing the label permuation test, should the nodes in the
        samples used for calculating the null distribution
        have the same degree distribution as the nodes in `targets`
       (ignored unless `calculate_pvalue` is True)
    seed : int or numpy Generator object, optional
        Seed to use for sampling from the nodes when performing the
        label permutation test
    reaction_to_gene_set_dict : dict of reaction id to sets of gene ids, optional
        Map between reaction ids and sets of gene ids. Must provide at least one of
        `model` or `reaction_to_gene_set_dict`, `reaction_to_gene_set_dict`
        takes precedence if both are provided.
    direction_split : bool, default=False
        Whether the network has had reactions split into _FORWARD and _REVERSE versions
    radius : int, default=2
        The radius to use for finding density, specifies how far out from
        a given node targets are counted towards density. A radius of 0 only
        counts the genes associated with the single node.
    essential : bool
        Whether for a gene to be in a neighborhood it should be
        essential for at least 1 reaction in that neighborhood. If
        False, all genes associated with reactions within the radius
        are counted as in the neighborhood. If True, only genes
        which are required for at least 1 reaction within the radius
        are counted as in the neighborhood.
    nodes : iterable of hashable, optional
        Subset of nodes to find the density for, if not provided defaults
        to all of the nodes in the network
    node_filter : callable of node id->bool or set of node ids, optional
        Filter nodes in the network to consider when finding neighborhoods.
        If a Callable, should take node ids as the only argument and return
        a bool, if True the node will be considered in neighborhoods,
        if False it will not be. If a set, only nodes in the set will be included
        in neighborhoods.
    weight : str, optional
        If provided indicates the edge parameter to be used as weights
        when finding distances from a central node to
        define a neighborhood. If None, all edges are treated as having a weight of 1.
    include_node : bool, default=True
        Whether to include the central node in a neighborhood
    min_neighborhood : int, default=1
        The minimum size of a gene neighborhood to calculate density for,
        any neighborhoods smaller than this size will result in a density
        of 0.0
    processes : int, optional
        Number of processes to use

    Returns
    -------
    target_density : dict of node id to gene target density
        Dict with keys corresponding to nodes in the network,
        and values corresponding to the density of gene targets in the
        neighborhood of that node (`nodes` and `node_filter` can be
        used to only )
    """
    if isinstance(gene_targets, pd.Series):
        gene_targets = gene_targets.to_dict()  # type: ignore
    elif isinstance(gene_targets, dict):
        pass  # Just pass through as is
    else:
        # Assume the object is interable, and try to iterate it
        try:
            gene_targets = {g: 1 for g in gene_targets}
        except TypeError:
            # The object is not iterable
            raise TypeError(
                f"`gene_targets` should be a pandas Series, dict, or iterable but received a {type(gene_targets)}"
            )
    assert isinstance(gene_targets, Mapping)

    def _gene_target_density(
        network: nx.Graph | nx.DiGraph,
        targets: Mapping[str, float],
        metabolic_model: cobra.Model | None = None,
        *,
        reaction_to_gene_dict: Mapping[NodeType, set[str]] | None = None,
        direction_split: bool = False,
        radius: int = DEFAULT_RADIUS,
        essential: bool = False,
        nodes: Iterable[NodeType] | None = None,
        node_filter: Callable[[NodeType], bool] | set[NodeType] | None = None,
        weight: str | None = None,
        include_node: bool = True,
        min_neighborhood: int = 1,
        processes: int | None = None,
    ):
        def _get_density(gene_ids: set[NodeType]):
            if len(gene_ids) < min_neighborhood:
                return 0.0
            return float(
                sum(cast(dict, targets).get(g, 0.0) for g in gene_ids)
            ) / len(gene_ids)

        return gene_neighborhood_map(
            _get_density,
            network=network,
            model=metabolic_model,
            reaction_to_gene_set_dict=reaction_to_gene_dict,
            direction_split=direction_split,
            radius=radius,
            essential=essential,
            nodes=nodes,
            node_filter=node_filter,
            weight=weight,
            include_node=include_node,
            processes=processes,
        )

    if not calculate_pvalue:
        return _gene_target_density(
            network=metabolic_network,
            targets=gene_targets,
            metabolic_model=metabolic_model,
            reaction_to_gene_dict=reaction_to_gene_set_dict,
            direction_split=direction_split,
            radius=radius,
            essential=essential,
            nodes=nodes,
            node_filter=node_filter,
            weight=weight,
            include_node=include_node,
            min_neighborhood=min_neighborhood,
            processes=processes,
        )
    density, pvalues = _gene_statistic_permutation_test(
        gene_statistic=_gene_target_density,  # ty: ignore[invalid-argument-type]
        network=metabolic_network,
        targets=gene_targets,
        model=metabolic_model,
        reaction_to_gene_set_dict=reaction_to_gene_set_dict,  # ty: ignore[invalid-argument-type]
        direction_split=direction_split,
        essential=essential,
        n_samples=n_samples,
        alternative=alternative,
        replace=False,
        match_associated_reaction_count=match_number_associated_reactions,
        seed=seed,
        # Kwargs
        radius=radius,
        nodes=nodes,
        node_filter=node_filter,
        weight=weight,
        include_node=include_node,
        min_neighborhood=min_neighborhood,
        processes=processes,
    )
    return density, pvalues


def gene_target_enrichment(
    metabolic_network: nx.Graph | nx.DiGraph,
    gene_targets: Iterable[str],
    metabolic_model: cobra.Model | None = None,
    *,
    reaction_to_gene_set_dict: Mapping[NodeType, set[str]] | None = None,
    direction_split: bool = False,
    radius: int = DEFAULT_RADIUS,
    essential: bool = False,
    nodes: Iterable[NodeType] | None = None,
    node_filter: Callable[[NodeType], bool] | set[NodeType] | None = None,
    weight: str | None = None,
    include_node: bool = True,
    min_neighborhood: int = 1,
    metric: Literal["odds-ratio", "p-value"] = "p-value",
    alternative: Literal["two-sided", "less", "greater"] = "greater",
    processes: int | None = None,
    **kwargs,
) -> dict[NodeType, float]:
    """
    Determine the enrichment of gene targets in the neighborhood of a reaction
    within a metabolic network

    Parameters
    ----------
    metabolic_network : nx.Graph or nx.DiGraph
        Metabolic network in the form of a reaction network, can be
        directed or undirected.
    gene_targets : list or set of str
        Targeted genes associated with reactions in the
        metabolic network. Result will be the enrichment in these targeted
        genes in a neighborhood of each reaction in the network
    metabolic_model : cobra.Model, optional
        Metabolic model from which the metabolic network was constructed
    reaction_to_gene_set_dict : dict of reaction id to sets of gene ids, optional
        Map between reaction ids and sets of gene ids. Must provide at least one of
        `model` or `reaction_to_gene_set_dict`, `reaction_to_gene_set_dict`
        takes precedence if both are provided.
    direction_split : bool, default=False
        Whether the reactions in the network were split into
        forward and reverse nodes
    radius : int, default=2
        The radius to use for defining a neighborhood around the reaction for
        finding enrichment, specifies how far out from a given node targets are
        counted towards enrichment. A radius of 0 only counts the genes
        associated with the single node.
    essential : bool
        Whether for a gene to be in a neighborhood it should be
        essential for at least 1 reaction in that neighborhood. If
        False, all genes associated with reactions within the radius
        are counted as in the neighborhood. If True, only genes
        which are required for at least 1 reaction within the radius
        are counted as in the neighborhood.
    nodes : iterable of hashable, optional
        Subset of nodes to find the enrichment for, if not provided defaults
        to all of the nodes in the network
    node_filter : callable of node id->bool or set of node ids, optional
        Filter nodes in the network to consider when finding neighborhoods.
        If a Callable, should take node ids as the only argument and return
        a bool, if True the node will be considered in neighborhoods,
        if False it will not be. If a set, only nodes in the set will be included
        in neighborhoods. Note that this filter will not be modified to account
        for split reaction directions, if the reactions have been split into
        forward and reverse in the network.
    weight : str, optional
        If provided indicates the edge parameter to be used as weights
        when finding distances from a central node to
        define a neighborhood. If None, all edges are treated as having a weight of 1.
    include_node : bool, default=True
        Whether to include the central node in a neighborhood
    min_neighborhood : int, default=1
        The minimum size of a gene neighborhood to calculate enrichment for,
        any neighborhoods smaller than this size will result in a p-value/odds-ratio
        of NaN
    metric : "odds-ratio" or "p-value", default="p-value"
        The enrichment metric to return in the Series, either the odds-ratio
        or the p-value (default) of the Fisher's exact test used to
        evaluate enrichment
    alternative : "two-sided", "less", or "greater", default="greater"
        The alternative hypothesis for the Fisher's exact test used to
        evaluate the enrichment
    processes : int, optional
        Number of processes to use
    kwargs
        Keyword arguments are passed to SciPy's
        `stats.fisher_exact <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fisher_exact.html>`_
        for performing the enrichment test.

    Returns
    -------
    target_enrichment : dict of node id to enrichment value
        Dict with keys corresponding to nodes in the network,
        and values corresponding to either the odds-ratio or the
        p-value (depending on the `value` of `metric`)
    """
    gene_targets = set(gene_targets)

    # Get a dict of reaction to gene set
    rxn_to_gene_dict = _create_rxn_to_gene_set_dict(
        model=metabolic_model,
        reaction_to_gene_set_dict=reaction_to_gene_set_dict,
        essential=essential,
        direction_split=direction_split,
    )
    # Get the filter set
    filter_set = _create_filter_set(
        network=metabolic_network, node_filter=node_filter
    )

    # Find the community gene set (possible background)
    rxn_node_set: set[NodeType] = (
        set(metabolic_network.nodes) & set(rxn_to_gene_dict.keys())
    ) - filter_set
    community_gene_set: set[str] = functools.reduce(
        operator.or_,
        (rxn_to_gene_dict.get(r, set()) for r in rxn_node_set),
        set(),
    )
    gene_targets &= community_gene_set
    if len(gene_targets) < 1:
        warn(
            "No targeted genes in metabolic network, p-values all 1.0, odds-ratios all 0.0"
        )
        if nodes is None:
            nodes = metabolic_network.nodes
        match metric:
            case "p-value":
                return {n: 1.0 for n in nodes}
            case "odds-ratio":
                return {n: 0.0 for n in nodes}
            case m:
                raise ValueError(
                    f"Expected either 'p-value' or 'odds-ratio' for metric, received: {m}"
                )
    total_gene_count = len(community_gene_set)

    def _get_enrichment(neighborhood_gene_ids: set[NodeType]):
        if len(neighborhood_gene_ids) < min_neighborhood:
            match metric:
                case "p-value":
                    return np.nan
                case "odds-ratio":
                    return np.nan
                case m:
                    raise ValueError(
                        f"Excpected 'p-value' or 'statistic' for metric, received {m}"
                    )
        fisher_res = stats.fisher_exact(
            [
                [
                    len(neighborhood_gene_ids & gene_targets),
                    len(neighborhood_gene_ids - gene_targets),
                ],
                [
                    len(gene_targets - neighborhood_gene_ids),
                    total_gene_count
                    - len(neighborhood_gene_ids | gene_targets),
                ],
            ],
            alternative=alternative,
            **kwargs,
        )
        match metric:
            case "p-value":
                return fisher_res.pvalue
            case "odds-ratio":
                return fisher_res.statistic
            case m:
                raise ValueError(
                    f"Excpected 'p-value' or 'statistic' for metric, received {m}"
                )

    return gene_neighborhood_map(
        _get_enrichment,
        network=metabolic_network,
        model=None,
        reaction_to_gene_set_dict=rxn_to_gene_dict,
        direction_split=direction_split,
        radius=radius,
        essential=essential,
        nodes=nodes,
        node_filter=node_filter,
        weight=weight,
        include_node=include_node,
        processes=processes,
    )


def find_dense_clusters(
    network: nx.Graph | nx.DiGraph,
    targets: list[Hashable] | Mapping[Hashable, float | int] | pd.Series,
    radius: int = DEFAULT_RADIUS,
    *,
    top_quantile_cutoff: float = 0.20,
    target_type: Literal["genes", "nodes"] = "nodes",
    **kwargs,
) -> pd.DataFrame:
    """Find the clusters within a network with high target density

    Parameters
    ----------
    network : nx.Graph | nx.DiGraph
        Network to find clusters from
    targets : list | dict | pd.Series
        Targets to find density of. Can be a list of nodes or genes, in
        which case all targets will have equal weight, or a dict or
        Series keyed by nodes/genes in the network which can specify
        a target weight. If a dict or Series, values should be ints
        or floats.
    radius : int, default=2
        Radius to use for finding density. Specifies how far out from a
        given node targets are counted towards density. A radius of 0
        only counts the single node, and so will just return the
        `targets` values back unchanged.
    top_quantile_cutoff : float
        Quantile cutoff for defining high density, the nodes within the
        top 100*`quantile`% of label density are considered high
        density. So a `top_quantile_cutoff` of 0.2 means that the top
        20% of mode dense nodes will be defined as high density. Must be
        between 0 and 1.
    target_type : {'genes', 'nodes'}, default='nodes'
        The type of targets, with 'genes' indicating the targets are
        genes (which will require that a COBRApy model is provided as a kwarg,
        i.e. `model=model`), and so gene target density will be used. If 'nodes',
        then the targets should be nodes in the network.
    kwargs
        Passed to `node_target_density`, or `gene_target_density` functions
        depending on `target_type`

    Returns
    -------
    pd.DataFrame
        A dataframe indexed by node id, with columns for density and
        cluster. The clusters are assigned integers starting from 0 to
        differentiate them. The clusters are not ordered, and so multiple
        calls to this method can results in different labels for the clusters.

    Notes
    -----
    This method finds the target density of the metabolic graph, and then identifies
    nodes with a high target density in their neighborhoods. Nodes without a high
    target densit are dropped from the graph, and then the connected components of
    the graph are then used as the high density clusters.
    """
    if target_type == "nodes":
        density = pd.Series(
            node_target_density(
                network=network, targets=targets, radius=radius, **kwargs
            )
        )
    elif target_type == "genes":
        density = pd.Series(
            gene_target_density(
                metabolic_network=network,
                gene_targets=targets,  # type: ignore
                radius=radius,
                **kwargs,
            )
        )
    else:
        raise ValueError(
            f"target_type must be 'nodes' or 'genes', but received {target_type}"
        )
    # Find which nodes are below the quantile density cutoff
    cutoff = np.quantile(density, 1 - top_quantile_cutoff)
    low_density_nodes = density[density < cutoff].index
    # Copy the network, and remove all low density nodes
    high_density_network = network.copy()
    high_density_network.remove_nodes_from(low_density_nodes)
    # Create a dataframe for the results
    res_df = pd.DataFrame(
        None,
        index=density[density >= cutoff].index,
        columns=["density", "cluster"],
        dtype="float",
    )
    # Find the connected components, and assign each to a cluster
    for current_cluster, connected_component in enumerate(
        nx.connected_components(high_density_network)
    ):
        nodes = list(connected_component)
        res_df.loc[nodes, "density"] = density[nodes]
        res_df.loc[nodes, "cluster"] = current_cluster
    res_df["cluster"] = res_df["cluster"].astype("int")
    return res_df


# endregion Main Functions
