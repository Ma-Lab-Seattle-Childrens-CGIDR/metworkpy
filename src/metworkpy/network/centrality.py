# The code for closeness_centrality_subset, betweenness_centrality_subset,
# _rescale, and _accumulate_subset is a modified
# version of the NetworkX closeness_centrality, betweenness_centrality_subset,
# _rescale, and _accumulate_subset functions respectively. Licensed
# under the BSD-3-Clause license reproduced below.
# The code was modified to change the scaling (so that the scale factor depends
# on the size of the subset), and to include the option for performing
# a permutation test to calculate a p-value for the centrality.
# NetworkX is licensed under the BSD-3-Clause license
# Reproduced below
# Copyright (c) 2004-2025, NetworkX Developers
# Aric Hagberg <hagberg@lanl.gov>
# Dan Schult <dschult@colgate.edu>
# Pieter Swart <swart@lanl.gov>
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
#  * Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#
#  * Neither the name of the NetworkX Developers nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
Submodule containing functions for finding centrality
of nodes in a network
"""

from __future__ import annotations

import functools
import itertools
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Literal, cast

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.centrality.betweenness import (
    _single_source_dijkstra_path_basic as dijkstra,  # type: ignore
)
from networkx.algorithms.centrality.betweenness import (
    _single_source_shortest_path_basic as shortest_path,  # type: ignore
)

from metworkpy.network._network_permutation_test import (
    _ApproxDoubleMatchedSamplerSimpleIter,
    _ApproxMatchedSamplerSimpleIter,
    _calculate_permuation_pvalue,
    _DoubleSamplerSimpleNoOverlapIter,
    _DoubleSamplerSimpleOverlapIter,
    _ExactDoubleMatchedSamplerSimpleNoOverlapIter,
    _ExactDoubleMatchedSamplerSimpleOverlapIter,
    _ExactMatchedSamplerSimpleIter,
    _get_degree_equivalence_classes,
    _node_statistic_permutation_test,
    _SamplerSimpleIter,
)


def closeness_centrality_subset(
    G: nx.Graph | nx.DiGraph,
    sources: Iterable[Hashable] | None = None,
    u: Hashable | None = None,
    *,
    distance: Hashable | None = None,
    wf_improved: bool = True,
    calculate_pvalue: bool = False,
    n_samples: int = 500,
    sample_node_filter: Callable[[str], bool] | set[str] | None = None,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
    match_degree: bool = False,
    exact_match: bool = True,
    seed: int | None | np.random.Generator = None,
) -> (
    float
    | dict[Hashable, float]
    | tuple[float, float]
    | tuple[dict[Hashable, float], dict[Hashable, float]]
):
    r"""Compute closeness centrality for nodes, considering only paths
    to a subset of other nodes.

    Subset closeness centrality, based on closeness centrality [1]_, of a
    node `u` is the reciprocal of the avergage shortest path distance
    to `u` over all reachable nodes which are in `sources`

    .. math::

        C(u) = \frac{n - 1}{\sum_{v=1}^{n-1} d(v, u)},

    where `d(v, u)` is the shortest-path distance between `v` and `u`, where
    `v` is in `sources`, and `n-1` is the number of nodes reachable from `u`.
    Notice that the closeness distance function computes the incoming
    distance to `u` for directed graphs. To use outward distance, act
    on `G.reverse()`.

    Notice that higher values of closeness indicate higher centrality.

    Wasserman and Faust propose an improved formula for graphs with
    more than one connected component. The result is "a ratio of the
    fraction of actors in the group who are reachable, to the average
    distance" from the reachable actors [2]_. You might think this
    scale factor is inverted but it is not. As is, nodes from small
    components receive a smaller closeness value. Letting `N` denote
    the number of nodes in the graph,

    .. math::

        C_{WF}(u) = \frac{n-1}{N-1} \frac{n - 1}{\sum_{v=1}^{n-1} d(v, u)},

    Parameters
    ----------
    G : graph
      A NetworkX graph
    sources : list of nodes, optional
        The nodes to use as sources for the shortest paths in closeness
    u : node, optional
      Return only the value for node u
    distance : edge attribute key, optional (default=None)
      Use the specified edge attribute as the edge distance in shortest
      path calculations.  If `None` (the default) all edges have a distance of 1.
      Absent edge attributes are assigned a distance of 1. Note that no check
      is performed to ensure that edges have the provided attribute.
    wf_improved : bool, optional (default=True)
      If True, scale by the fraction of nodes reachable. This gives the
      Wasserman and Faust improved formula. For single component graphs
      it is the same as the original formula.
    calculate_pvalue : bool, default=True
      Whether to use permutation testing to calculate p-values for
      the subset closeness centrality for each node
    n_samples : int,default=500
        Number of samples to use for calculating the p-values
    sample_node_filter : callable of node id->bool or set of node ids, optional
        Filter nodes in the network to consider when sampling.
        If a Callable, should take node ids as the only argument and return
        a bool, if True the node will be considered for sampling. If a set, only
        nodes in the set will be sampled from.
    sample_from : Iterable of str,optional
        When sampling, what should be sampled from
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
    nodes : dictionary
      Dictionary of nodes with closeness centrality as the value.

    Notes
    -----
    This function is the
    `closeness_centrality <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.centrality.closeness_centrality.html>`_
    function from
    `NetworkX <https://networkx.org/>`_ modified
    to only compute distances to a subset of the nodes in the graph. NetworkX
    is licensed under a
    `BSD-3-Clause license <https://github.com/networkx/networkx?tab=License-1-ov-file>`_.

    The closeness centrality is normalized to `(n-1)/(|T|-1)` where
    `n` is the number of targets in the connected part of graph
    containing the node, and `|T|` is the total number of targets. If the graph
    is not completely connected, this algorithm computes the closeness centrality
    for each connected part separately scaled by the number of targets in that parts.

    If the 'distance' keyword is set to an edge attribute key then the
    shortest-path length will be computed using Dijkstra's algorithm with
    that edge attribute as the edge weight.

    The closeness centrality uses *inward* distance to a node, not outward.
    If you want to use outword distances apply the function to `G.reverse()`

    References
    ----------
    .. [1] Linton C. Freeman: Centrality in networks: I.
       Conceptual clarification. Social Networks 1:215-239, 1979.
       https://doi.org/10.1016/0378-8733(78)90021-7
    .. [2] pg. 201 of Wasserman, S. and Faust, K.,
       Social Network Analysis: Methods and Applications, 1994,
       Cambridge University Press.
    """

    def _closeness_centrality_subset(
        G: nx.Graph | nx.DiGraph,
        sources: Iterable[Hashable] | None = None,
        u: Hashable | None = None,
        *,
        distance: Hashable | None = None,
        wf_improved: bool = True,
    ):
        if G.is_directed():
            assert isinstance(G, nx.DiGraph), "NetworkX is_directed failed"
            G = G.reverse()
        if distance is not None:
            # use Dijkstra's algorithm with specified attribute as edge weight
            path_length = functools.partial(
                nx.single_source_dijkstra_path_length, weight=distance
            )
        else:
            path_length = nx.single_source_shortest_path_length
        if u is None:
            nodes = G.nodes
        else:
            nodes = [u]
        assert isinstance(nodes, Iterable), (
            "Can't iterate over nodes in the network"
        )
        if sources is None:
            sources = cast(Iterable, G.nodes)
        sources_set = set(sources)
        closeness_dict = {}
        target_count = len(sources_set)
        for n in nodes:
            sp = path_length(G, n)  # ty: ignore[missing-argument]
            totsp = 0.0
            reachable_targets = 0.0
            for id, length in sp.items():
                if id in sources_set:
                    totsp += length
                    reachable_targets += 1.0
            _closeness_centrality = 0.0
            if totsp > 0.0 and target_count > 1:
                _closeness_centrality = (reachable_targets - 1.0) / totsp
                # normalize to number of nodes-1 in connected part
                if wf_improved:
                    s = (reachable_targets - 1.0) / (target_count - 1)
                    _closeness_centrality *= s
            closeness_dict[n] = _closeness_centrality
        if u is not None:
            return closeness_dict[u]
        return closeness_dict

    if not calculate_pvalue:
        return _closeness_centrality_subset(
            G=G,
            sources=sources,
            u=u,
            distance=distance,
            wf_improved=wf_improved,
        )
    if sources is None:
        raise ValueError(
            "Unable to perform permutation testing because sources is None"
        )
    # Handle matching of degree if desired (can be exact or approximate)
    if match_degree and exact_match:
        source_node_sampler = _ExactMatchedSamplerSimpleIter(
            sample_classes=_get_degree_equivalence_classes(network=G),
            input_sample=sources,  # ty: ignore[invalid-argument-type]
            item_filter=sample_node_filter,
            iter_limit=n_samples,
            replace=False,
            seed=seed,
        )
    elif match_degree and not exact_match:
        source_node_sampler = _ApproxMatchedSamplerSimpleIter(
            sample_classes=_get_degree_equivalence_classes(network=G),
            input_sample=sources,  # ty: ignore[invalid-argument-type]
            item_filter=sample_node_filter,
            iter_limit=n_samples,
            replace=False,
            seed=seed,
        )
    else:
        source_node_sampler = _SamplerSimpleIter(
            sample_from=G.nodes,
            sample_size=len(list(sources)),
            item_filter=sample_node_filter,
            iter_limit=n_samples,
            replace=False,
            seed=seed,
        )
    if u is not None:
        null_distribution = np.empty((n_samples,), dtype=np.float64)
        centrality = _closeness_centrality_subset(
            G=G,
            sources=sources,
            u=u,
            distance=distance,
            wf_improved=wf_improved,
        )
        for idx, node_sample in enumerate(source_node_sampler):
            null_distribution[idx] = _closeness_centrality_subset(
                G=G,
                sources=node_sample,
                u=u,
                distance=distance,
                wf_improved=wf_improved,
            )
        eps = (
            0
            if not np.isdtype(null_distribution.dtype, "real floating")
            else np.finfo(null_distribution.dtype).eps * 100
        )
        gamma = np.abs(eps * centrality)
        prob_less = float(
            np.count_nonzero(null_distribution <= centrality + gamma) + 1
        ) / float(n_samples + 1)
        prob_greater = float(
            np.count_nonzero(null_distribution >= centrality - gamma) + 1
        ) / float(n_samples + 1)
        match alternative:
            case "less":
                pvalue = prob_less
            case "greater":
                pvalue = prob_greater
            case "two-sided":
                pvalue = 2 * min(prob_less, prob_greater)
            case _:
                raise ValueError(
                    f"alternative must be 'less', 'greater', or 'two-sided', but received {alternative}"
                )
        return centrality, pvalue
    else:

        def _calculate_subset_closeness_statistic(
            network: nx.Graph | nx.DiGraph,
            targets: Mapping[str, float | int],
            **kwargs,
        ):
            return _closeness_centrality_subset(
                G=network, sources=targets, **kwargs
            )

        centrality, pvalues = _node_statistic_permutation_test(
            network=G,
            targets=sources,  # ty: ignore[invalid-argument-type]
            node_statistic=_calculate_subset_closeness_statistic,
            # Parameters of permutation test
            n_samples=n_samples,
            sample_node_filter=sample_node_filter,
            alternative=alternative,
            replace=False,
            match_degree=match_degree,
            seed=seed,
            # kwargs to _closeness_centrality_subset
            u=u,
            distance=distance,
            wf_improved=wf_improved,
        )
        return centrality, pvalues


def betweenness_centrality_subset(
    G: nx.Graph | nx.DiGraph,
    sources: Iterable[Hashable] | None = None,
    targets: Iterable[Hashable] | None = None,
    *,
    normalized=True,
    weight=None,
    endpoints: bool = False,
    calculate_pvalue: bool = False,
    n_samples: int = 500,
    allow_sample_overlap: bool = True,
    sample_node_filter: Callable[[str], bool] | set[str] | None = None,
    alternative: Literal["less", "greater", "two-sided"] = "greater",
    match_degree: bool = False,
    exact_match: bool = True,
    seed: int | None | np.random.Generator = None,
) -> (
    dict[Hashable, float] | tuple[dict[Hashable, float], dict[Hashable, float]]
):
    r"""Compute betweenness centrality for a subset of nodes.

    .. math::

       c_B(v) =\sum_{s \in S,t \in T} \frac{\sigma(s, t|v)}{\sigma(s, t)}

    where :math:`S` is the set of sources and :math:`T` is the set of targets,
    :math:`\sigma(s, t)` is the number of shortest :math:`(s, t)`-paths,
    and :math:`\sigma(s, t|v)` is the number of those paths
    passing through some  node :math:`v` other than :math:`s, t`.
    If :math:`s = t`, :math:`\sigma(s, t) = 1`,
    and if :math:`v \in {s, t}`, :math:`\sigma(s, t|v) = 0` [2]_.

    The normalization is slightly different from NetworkX,
    as it normalizes only to the possible (s,t) pairs in sources and
    targets, rather than to all possible (s,t) pairs in the network.


    Parameters
    ----------
    G : graph
      A NetworkX graph.
    sources : list of nodes
      nodes to use as sources for shortest paths in betweenness calculation. if none,
      all nodes in the network are used as sources.
    targets : list of nodes
      nodes to use as targets for shortest paths in betweenness. if none, all nodes in the
      network are used as sources.
    normalized : bool, optional
      If True the betweenness values are normalized by :math:`2/((n-1)(n-2))`
      for graphs, and :math:`1/((n-1)(n-2))` for directed graphs where :math:`n`
      is the number of nodes in targets.
    weight : None or string, optional (default=None)
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.
      Weights are used to calculate weighted shortest paths, so they are
      interpreted as distances.
    endpoints : bool
      If `True`, include the endpoints $s$ and $t$ in the shortest path counts.
      This is taken into account when rescaling the values.

    Returns
    -------
    nodes : dictionary
       Dictionary of nodes with betweenness centrality as the value.

    Notes
    -----
    The basic algorithm is from [1]_.

    For weighted graphs the edge weights must be greater than zero.
    Zero edge weights can produce an infinite number of equal length
    paths between pairs of nodes.

    The normalization might seem a little strange but it is
    designed to make betweenness_centrality(G) be the same as
    betweenness_centrality_subset(G,sources=G.nodes(),targets=G.nodes()).

    The total number of paths between source and target is counted
    differently for directed and undirected graphs. Directed paths
    are easy to count. Undirected paths are tricky: should a path
    from "u" to "v" count as 1 undirected path or as 2 directed paths?

    References
    ----------
    .. [1] Ulrik Brandes, A Faster Algorithm for Betweenness Centrality.
       Journal of Mathematical Sociology 25(2):163-177, 2001.
       https://doi.org/10.1080/0022250X.2001.9990249
    .. [2] Ulrik Brandes: On Variants of Shortest-Path Betweenness
       Centrality and their Generic Computation.
       Social Networks 30(2):136-145, 2008.
       https://doi.org/10.1016/j.socnet.2007.11.001
    """

    def _betweenness_centrality_subset(
        G: nx.Graph | nx.DiGraph,
        sources: Iterable[Hashable] | None = None,
        targets: Iterable[Hashable] | None = None,
        normalized=True,
        weight=None,
        endpoints: bool = False,
    ) -> dict[Hashable, float]:

        betweenness_dict = dict.fromkeys(G, 0.0)  # b[v]=0 for v in G
        if sources is None:
            sources = G.nodes
        if targets is None:
            targets = G.nodes
        for s in sources:
            # single source shortest paths
            if weight is None:  # use BFS
                S, P, sigma, _ = shortest_path(G, s)
            else:  # use Dijkstra's algorithm
                S, P, sigma, _ = dijkstra(G, s, weight)
            if endpoints:
                betweenness_dict = _accumulate_subset_endpoints(
                    betweenness_dict, S, P, sigma, s, targets
                )
            else:
                betweenness_dict = _accumulate_subset_basic(
                    betweenness_dict, S, P, sigma, s, targets
                )
        betweenness_dict = _rescale(
            betweenness_dict,
            sources=set(sources),
            targets=set(targets),
            normalized=normalized,
            directed=G.is_directed(),
            endpoints=endpoints,
        )
        return betweenness_dict

    if not calculate_pvalue:
        return _betweenness_centrality_subset(
            G=G,
            sources=sources,
            targets=targets,
            normalized=normalized,
            weight=weight,
            endpoints=endpoints,
        )
    # NOTES:
    # - Need to handle combinations of allow_sample_overlap, and exact_match
    # - Need to get two sample sets, these can be overlapping or not
    #   depending on value of allow_sample_overlap
    # - If sample overlap is allowed, just sample the nodes separately (i.e.
    #   create two sampler iterators (of appropriate degree matching)
    #   and run them to get samples). If overlap is not allowed,
    #   create a single sample iterator, and split the
    # - Create a set of iterators which return two node sets, and capture this
    #   in the _network_bootstrapping, and move the logic there instead of making
    #   this function enormous
    # - Also, handle the case when we only have sources or targets
    #   (just hand None as the other)
    if sources is None or targets is None:
        if not allow_sample_overlap:
            raise ValueError(
                "If sources or targets is None, can't avoid overlap"
            )
        if sources is not None:
            if match_degree and exact_match:
                source_node_sampler = _ExactMatchedSamplerSimpleIter(
                    sample_classes=_get_degree_equivalence_classes(network=G),
                    input_sample=sources,  # ty: ignore[invalid-argument-type]
                    item_filter=sample_node_filter,
                    iter_limit=n_samples,
                    replace=False,
                    seed=seed,
                )
            elif match_degree and not exact_match:
                source_node_sampler = _ApproxMatchedSamplerSimpleIter(
                    sample_classes=_get_degree_equivalence_classes(network=G),
                    input_sample=sources,  # ty: ignore[invalid-argument-type]
                    item_filter=sample_node_filter,
                    iter_limit=n_samples,
                    replace=False,
                    seed=seed,
                )
            else:
                source_node_sampler = _SamplerSimpleIter(
                    sample_from=G.nodes,
                    sample_size=len(list(sources)),
                    item_filter=sample_node_filter,
                    iter_limit=n_samples,
                    replace=False,
                    seed=seed,
                )

            def target_node_sampler_fn():
                while True:
                    yield None

            target_node_sampler = target_node_sampler_fn()
        else:
            if targets is None:
                raise ValueError(
                    "If both sources and targets are None, can't perform permutaiton testing"
                )
            if match_degree and exact_match:
                target_node_sampler = _ExactMatchedSamplerSimpleIter(
                    sample_classes=_get_degree_equivalence_classes(network=G),
                    input_sample=targets,  # ty: ignore[invalid-argument-type]
                    item_filter=sample_node_filter,
                    iter_limit=n_samples,
                    replace=False,
                    seed=seed,
                )
            elif match_degree and not exact_match:
                target_node_sampler = _ApproxMatchedSamplerSimpleIter(
                    sample_classes=_get_degree_equivalence_classes(network=G),
                    input_sample=targets,  # ty: ignore[invalid-argument-type]
                    item_filter=sample_node_filter,
                    iter_limit=n_samples,
                    replace=False,
                    seed=seed,
                )
            else:
                target_node_sampler = _SamplerSimpleIter(
                    sample_from=G.nodes,
                    sample_size=len(list(targets)),
                    item_filter=sample_node_filter,
                    iter_limit=n_samples,
                    replace=False,
                    seed=seed,
                )

            def source_node_sampler_fn():
                while True:
                    yield None

            source_node_sampler = source_node_sampler_fn()
        node_sample_iterator = zip(source_node_sampler, target_node_sampler)
    else:
        # Sources and targets are both not None
        if match_degree:
            if allow_sample_overlap:
                # Match degree, allow overlap
                if exact_match:
                    node_sample_iterator = (
                        _ExactDoubleMatchedSamplerSimpleOverlapIter(
                            sample_classes=_get_degree_equivalence_classes(
                                network=G
                            ),
                            input_sample1=sources,  # ty: ignore[invalid-argument-type]
                            input_sample2=targets,  # ty: ignore[invalid-argument-type]
                            item_filter=sample_node_filter,
                            iter_limit=n_samples,
                            replace=False,
                            seed=seed,
                        )
                    )
                else:
                    node_sample_iterator = (
                        _ApproxDoubleMatchedSamplerSimpleIter(
                            sample_classes=_get_degree_equivalence_classes(
                                network=G
                            ),
                            input_sample1=sources,  # ty: ignore[invalid-argument-type]
                            input_sample2=targets,  # ty: ignore[invalid-argument-type]
                            item_filter=sample_node_filter,
                            iter_limit=n_samples,
                            replace=False,
                            seed=seed,
                        )
                    )
            else:
                # Match degree, don't allow overlap
                if exact_match:
                    node_sample_iterator = (
                        _ExactDoubleMatchedSamplerSimpleNoOverlapIter(
                            sample_classes=_get_degree_equivalence_classes(
                                network=G
                            ),
                            input_sample1=sources,  # ty: ignore[invalid-argument-type]
                            input_sample2=targets,  # ty: ignore[invalid-argument-type]
                            iter_limit=n_samples,
                            replace=False,
                            seed=seed,
                        )
                    )
                else:
                    raise ValueError(
                        "Can't perform approximate degree matching if allow_overlap is False"
                    )
        else:
            if allow_sample_overlap:
                node_sample_iterator = _DoubleSamplerSimpleOverlapIter(
                    sample_from=G.nodes,
                    sample_size1=len(list(sources)),
                    sample_size2=len(list(targets)),
                    item_filter=sample_node_filter,
                    iter_limit=n_samples,
                    replace=False,
                    seed=seed,
                )
            else:
                node_sample_iterator = _DoubleSamplerSimpleNoOverlapIter(
                    sample_from=G.nodes,
                    sample_size1=len(list(sources)),
                    sample_size2=len(list(targets)),
                    item_filter=sample_node_filter,
                    iter_limit=n_samples,
                    replace=False,
                    seed=seed,
                )

    sample_statistic = pd.Series(
        _betweenness_centrality_subset(
            G,
            sources=sources,
            targets=targets,
            normalized=normalized,
            weight=weight,
            endpoints=endpoints,
        )
    )
    # Get the approximate null distribution using permutation testing
    null_distribution = pd.DataFrame(
        np.nan,
        index=range(n_samples),
        columns=sample_statistic.index,
        dtype="float",
    )
    for iter, (sources_sample, targets_sample) in enumerate(
        node_sample_iterator
    ):
        null_distribution.loc[iter] = pd.Series(
            _betweenness_centrality_subset(
                G,
                sources=sources,
                targets=targets,
                normalized=normalized,
                weight=weight,
                endpoints=endpoints,
            )
        )
    sample_pvalues = _calculate_permuation_pvalue(
        sample_statistic=sample_statistic,
        null_distribution=null_distribution,
        alternative=alternative,
    )
    return sample_statistic.to_dict(), sample_pvalues.to_dict()


def betweenness_centrality_bipartite_subset(
    G: nx.Graph | nx.DiGraph,
    node_partition: Iterable[Hashable],
    sources: Iterable[Hashable] | None = None,
    targets: Iterable[Hashable] | None = None,
    normalized: bool = True,
    endpoints: bool = False,
):
    r"""
    Compute betweenness centrality for a subset of
    nodes on a bipartite network, where the node subset
    comes from one of the partitions and nodes in the
    other partitions are treated as edges

    .. math::

       c_B(v) =\sum_{s,t \in T} \frac{\sigma(s, t|v)}{\sigma(s, t)}

    where :math:`T` is the set of targets, :math:`\sigma(s, t)` is the number of
    shortest :math:`(s, t)`-paths, and :math:`\sigma(s, t|v)` is the number of
    those paths passing through some  node :math:`v` other than :math:`s, t`.
    If :math:`s = t`, :math:`\sigma(s, t) = 1`, and if :math:`v \in {s, t}`,
    :math:`\sigma(s, t|v) = 0` [2]_.

    The betweenness can also be further normalized to
    the number of possible pairs of s and t.

    Parameters
    ----------
    G : graph
      A NetworkX graph, should be a bipartite graph (this condition is not checked).
    node_partition : Iterable[Hashable]
      One of the two sets of nodes in the bipartite graph, specifically
      the set which contains all the targets
    sources : list of nodes
      Nodes to use as sources for shortest paths in betweenness calculation. if none,
      all nodes in the network are used as sources. All sources should
      be in the same subset of the bipartite graph (this is not checked).
    targets : list of nodes
      Nodes to use as targets for shortest paths in betweenness calculation. if none,
      all nodes in the network are used as sources. All sources should
      be in the same subset of the bipartite graph (this is not checked).
    normalized : bool, optional
      If True the betweenness values are normalized by :math:`2/((n-1)(n-2))`
      for graphs, and :math:`1/((n-1)(n-2))` for directed graphs where :math:`n`
      is the number of nodes in targets.
    endpoints : bool
      If `True`, include the endpoints $s$ and $t$ in the shortest path counts.
      This is taken into account when rescaling the values.

    Returns
    -------
    nodes : dictionary
       Dictionary of nodes with betweenness centrality as the value. This
       includes betweenness values for all the nodes in the Graph
       (in both sets of the partition).

    Notes
    -----
    The basic algorithm is from [1]_.

    The total number of paths between source and target is counted
    differently for directed and undirected graphs. Directed paths
    are easy to count. Undirected paths are tricky: should a path
    from "u" to "v" count as 1 undirected path or as 2 directed paths?

    For betweenness_centrality we report the number of undirected
    paths when G is undirected.

    For betweenness_centrality_subset the reporting is different.
    If the source and target subsets are the same, then we want
    to count undirected paths. But if the source and target subsets
    differ -- for example, if sources is {0} and targets is {1},
    then we are only counting the paths in one direction. They are
    undirected paths but we are counting them in a directed way.
    To count them as undirected paths, each should count as half a path.

    References
    ----------
    .. [1] Ulrik Brandes: A Faster Algorithm for Betweenness Centrality.
       Journal of Mathematical Sociology 25(2):163-177, 2001.
       https://doi.org/10.1080/0022250X.2001.9990249
    .. [2] Ulrik Brandes: On Variants of Shortest-Path Betweenness
       Centrality and their Generic Computation.
       Social Networks 30(2):136-145, 2008.
       https://doi.org/10.1016/j.socnet.2007.11.001
    """
    # All nodes start with 0.0 betweenness
    betweenness_dict = dict.fromkeys(G, 0.0)
    # Project the network onto the node partition
    projected_graph = nx.bipartite.projected_graph(G, node_partition)
    # If no sources are provided, use all nodes in node_partition
    if sources is None:
        sources = projected_graph.nodes
    # If no targets provided, use sources
    if targets is None:
        targets = projected_graph.nodes
    # For each source,
    for s in sources:
        # single source shortest paths
        S, P, sigma, _ = shortest_path(projected_graph, s)
        if endpoints:
            betweenness_dict = _accumulate_bipartite_subset_endpoints(
                G, betweenness_dict, S, P, sigma, s, targets
            )
        else:
            betweenness_dict = _accumulate_bipartite_subset_basic(
                G, betweenness_dict, S, P, sigma, s, targets
            )
    betweenness_dict = _rescale(
        betweenness_dict,
        sources=set(sources),
        targets=set(targets),
        normalized=normalized,
        directed=G.is_directed(),
    )
    return betweenness_dict


def _common_neighbors(
    G: nx.Graph | nx.DiGraph, n1: Hashable, n2: Hashable
) -> set[Hashable]:
    if G.is_directed():
        assert isinstance(G, nx.DiGraph)
        return set(G.successors(n1)) & set(G.predecessors(n2))
    return set(G.neighbors(n1)) & set(G.neighbors(n2))


# NOTE:
# G is the non-projected graph, used for finding common neighbors
# Betweenness dict is the betweenness to update
# S is a stack of nodes visited on the BFS
# P is a dict of node to list of predecessors (on ANY shortest path)
# Sigma[v] is a count of shortest paths from source to v
# delta[v] is the dependency of source on v \in V (starts at 0.0)
def _accumulate_bipartite_subset_basic(
    G: nx.Graph | nx.DiGraph,
    betweenness_dict: dict[Hashable, float],
    S,  # Nodes on paths
    P,  # Predecessors
    sigma: dict[Hashable, float],  # Path counts
    source: Hashable,  # Source Node
    targets: Iterable[Hashable],  # Set of targets
):
    delta = dict.fromkeys(G, 0.0)
    target_set = set(targets) - {source}
    # S is a stack that we will go through to
    # visit the nodes from the BFS in reverse order
    while S:
        # w is the current node
        w = S.pop()
        for v in P[w]:
            if w in target_set:
                c = (sigma[v] / sigma[w]) * (1.0 + delta[w])
            else:
                c = delta[w] * sigma[v] / sigma[w]
            for u in _common_neighbors(G, v, w):
                betweenness_dict[u] += c
            delta[v] += c
        if w != source:
            betweenness_dict[w] += delta[w]
    return betweenness_dict


def _accumulate_bipartite_subset_endpoints(
    G: nx.Graph | nx.DiGraph,
    betweenness_dict: dict[Hashable, float],
    S,  # Nodes on paths
    P,  # Predecessors
    sigma: dict[Hashable, float],  # Path counts
    source: Hashable,  # Source Node
    targets: Iterable[Hashable],  # Set of targets
):
    # Since source is in sources, update betweenness to account for
    # it being on all paths
    betweenness_dict[source] += len(S) - 1
    delta = dict.fromkeys(G, 0.0)
    target_set = set(targets) - {source}
    # S is a stack that we will go through to
    # visit the nodes from the BFS in reverse order
    while S:
        # w is the current node
        w = S.pop()
        # Go through w's predecessors
        for v in P[w]:
            if w in target_set:
                c = (sigma[v] / sigma[w]) * (1.0 + delta[w])
            else:
                c = delta[w] * sigma[v] / sigma[w]
            for u in _common_neighbors(G, v, w):
                betweenness_dict[u] += c
            delta[v] += c
        if w != source:
            if w in targets:
                betweenness_dict[w] += delta[w] + 1
            else:
                betweenness_dict[w] += delta[w]
    return betweenness_dict


def _accumulate_subset_basic(betweenness, S, P, sigma, s, targets):
    delta = dict.fromkeys(S, 0.0)
    target_set = set(targets) - {s}
    while S:
        w = S.pop()
        if w in target_set:
            coeff = (delta[w] + 1.0) / sigma[w]
        else:
            coeff = delta[w] / sigma[w]
        for v in P[w]:
            delta[v] += sigma[v] * coeff
        if w != s:
            betweenness[w] += delta[w]
    return betweenness


def _accumulate_subset_endpoints(betweenness, S, P, sigma, s, targets):
    # Update betweenness to account for s being on all paths,
    # and being a source
    betweenness[s] += len(S) - 1
    delta = dict.fromkeys(S, 0.0)
    target_set = set(targets) - {s}
    while S:
        w = S.pop()
        if w in target_set:
            coeff = (delta[w] + 1.0) / sigma[w]
        else:
            coeff = delta[w] / sigma[w]
        for v in P[w]:
            delta[v] += sigma[v] * coeff
        if w != s:
            if w in targets:
                betweenness[w] += delta[w] + 1
            else:
                betweenness[w] += delta[w]
    return betweenness


def _rescale(
    betweenness: dict[Hashable, float],
    sources: set[Hashable],
    targets: set[Hashable],
    normalized: bool = True,
    directed: bool = False,
    endpoints: bool = False,
):
    """
    betweenness_centrality_subset helper.

    Uses different normalization that the default in networkx
    """
    # First, determine if rescaling is neccesary
    if len(sources) == 0 or len(targets) == 0 or len(sources | targets) < 2:
        # No rescaling necessary: b=0 for all nodes
        return betweenness

    if normalized:
        # Find the sizes of overlaps of source/target for claculating the
        # number of paths
        source_target_intersection = len(sources & targets)
        source_not_target = len(sources - targets)
        if endpoints:
            # Since v can be an endpoint, it doesn't matter
            # if its in one of the sets,
            # we only have to ensure the source and target are different
            source_and_target_scale = 1.0 / (
                source_not_target * len(targets)
                + source_target_intersection * (len(targets) - 1)
            )
            source_scale = source_and_target_scale
            target_scale = source_and_target_scale
            neither_scale = source_and_target_scale
        else:
            # v can't be an endpoint, so if it is in source
            # need to remove it (only in source)
            if len(sources) > 1:
                # There is another source beside v
                if source_not_target > 0:
                    # If there is any v in sources only, source_not_target must be greater than 0
                    # However, this could still result in a 0 division if no such v exists,
                    # even though the source_scale will neved be used, the function
                    # will error
                    # So we add a check to ensure that there is at least 1 source not target

                    # In this case we still need to see if we can have any valid paths,
                    # we may not have valid paths in the case where there are two sources,
                    # v is in sources, but the other source is also the only target
                    if (
                        # This is the case where the other source is not also a target,
                        # and we know that we have at least one target to create a valid path
                        source_not_target > 1
                    ) or (
                        # This is the case where the other source is a target,
                        # but there is a valid additional target
                        source_target_intersection > 0 and len(targets) > 1
                    ):
                        source_scale = 1.0 / (
                            (source_not_target - 1) * len(targets)
                            + source_target_intersection * (len(targets) - 1)
                        )
                    else:
                        # Here we have no valid paths that could go throug v,
                        # so v will have a betweenness of 0, set this to 1
                        # so that errors aren't thrown, but the value should always
                        # end up being 0
                        source_scale = 1.0
                else:
                    # Here, there is at least two sources, but no source_not_target,
                    # which means that no v which is only in source exists
                    # thus this will never be used
                    source_scale = None
            else:
                # There are no nodes that are only in source
                # so this is multiplied by 0
                source_scale = 1.0
            # Now it is only in target
            # So needs to be removed from targets
            if len(targets) > 1:
                # There is another target beside v
                target_scale = 1.0 / (
                    source_not_target * (len(targets) - 1)
                    + (source_target_intersection) * (len(targets) - 1)
                )
            else:
                # There is only 1 target, and it is the v being scaled
                target_scale = 1.0
            # Now it is in both
            # so needs to be removed from source and target sets
            if len(sources) > 1 and len(targets) > 1:
                # So there is at least 1 other node in source/target

                # But what if it is the same node?
                # That would mean that the source_not_target would be 0, and
                # the source-target intersection would be 1.0, so we would have a division by 0
                if (
                    source_not_target
                    > 0  # Have a non-v source, and we already know there is a non-v target
                    or (
                        source_target_intersection > 1 and len(targets) > 2
                    )  # Have at least one more in the intersection, and an additional target
                    or (
                        source_target_intersection > 2
                    )  # Have two nodes in the intersection
                ):
                    source_and_target_scale = 1.0 / (
                        source_not_target * (len(targets) - 1)
                        + (source_target_intersection - 1)
                        * (len(targets) - 2)  # 2 because remove start and v
                    )
                else:
                    # No valid paths go through v, so this is multiplied by 0
                    source_and_target_scale = 1.0
            else:
                # No possible paths go through v, so this is multiplied by 0
                source_and_target_scale = 1.0
            # Not v is in neigher set
            neither_scale = 1.0 / (
                source_not_target * len(targets)
                + source_target_intersection * (len(targets) - 1)
            )
        # NOTE: Don't need the divide by 2 here regardless
        # of if the graph is directed because:
        # - If the graph is not directed, the factor of 2 should
        #   also be divided from the number of paths and that would
        #   cancel with the path directedness correction
        # - If the graph is directed, no correction needs to be
        #   applied
        # So in either case, the above scales handle the directedness
    else:
        source_and_target_scale = 1.0
        source_scale = 1.0
        target_scale = 1.0
        neither_scale = 1.0
        if not directed:
            # If not directed, need to divide by 2 since
            # we shouldn't count the path in both directions
            source_and_target_scale /= 2.0
            source_scale /= 2.0
            target_scale /= 2.0
            neither_scale /= 2.0
    for v in betweenness:
        if v in sources and v in targets:
            # In both
            betweenness[v] *= source_and_target_scale
        elif v in sources:
            # In sources but not targets
            assert source_scale is not None
            betweenness[v] *= source_scale
        elif v in targets:
            # In targets but not sources
            betweenness[v] *= target_scale
        else:
            # In neither
            betweenness[v] *= neither_scale

    return betweenness


#######################################
# Code below is not based on NetworkX #
#######################################


def find_load_values(
    network: nx.DiGraph | nx.Graph,
    k: int = 1,
    endpoints: bool = False,
) -> dict[str, float]:
    """
    Find the load values of metabolites or reactions in a metabolic network

    Parameters
    ----------
    network : nx.DiGraph or nx.Graph
        The network to find the load values for
    k : int,default=1
        The number of shortest paths between each pair
        of nodes in the network to use for calculating the
        load for a node
    endpoints: bool,default=False
        Whether to include enpoints as being on a path

    Returns
    -------
    dict of str to float
        The load values for each node in the network

    Notes
    -----
    Load values are 'hot spots' in the metabolic network, calculated
    based on the ration between the number of k-shortest paths passing
    through a node, and the number of neighbors the node has (
    compared to the average load in the network) [1].

    References
    ----------
    .. [1] Rahman, S. A.; Schomburg, D. Observing Local and Global
       Properties of Metabolic Pathways: ‘Load Points’ and ‘Choke Points’
       in the Metabolic Networks. Bioinformatics 2006, 22 (14), 1767–1774.
       https://doi.org/10.1093/bioinformatics/btl181
    """

    load_dict = {}

    btwness_count = defaultdict(int)
    num_paths = 0

    # Get the betweenness of nodes
    for u, v in itertools.combinations(network.nodes, 2):
        for p in itertools.islice(
            nx.shortest_simple_paths(network, source=u, target=v), k
        ):
            num_paths += 1
            for n in p if endpoints else p[1:-1]:
                btwness_count[n] += 1
        if network.is_directed():
            for p in itertools.islice(
                nx.shortest_simple_paths(network, source=v, target=u), k
            ):
                num_paths += 1
                for n in p if endpoints else p[1:-1]:
                    btwness_count[n] += 1

    # Get the degree of nodes, and the degree sum
    degree = network.degree()
    degree_sum = len(network.edges) * 2

    # Get average load
    average_load = num_paths / degree_sum

    # Calculate the load
    for n in network:
        node_btwn = btwness_count[n]
        if node_btwn == 0:
            load_dict[n] = 0
            continue
        deg = degree[n]
        load_dict[n] = np.log10((node_btwn / deg) / average_load)

    return load_dict
