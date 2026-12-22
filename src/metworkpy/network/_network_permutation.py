"""
Helper functions for calculating permutation test based
p-values for the network metrics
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

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


class _MatchedPermuter:
    """
    An iterator which generates permutations which are matched to the input sample,
    by sampling the appropriate number of

    Parameters
    ----------
    sample_classes : iterable of set of str
        The equivalence classes of possible items, where each set represents items which
        share a property.
    input_sample : iterable of str
        The input sample to match the properties of
    replace : bool,default=False
        Whether to sample with replacement or not
    seed : int or np.random.Generator,optional
        Seed to use for the permutation to ensure consistency

    Yields
    ------
    matched_permutation : list[str]
        A permutation of the input sample classes matching the input_sample,
        that is with the sample number of samples from each of the sample classes
    """

    @dataclass
    class MatchedSamples:
        count: int
        samples: list[str]

    def __init__(
        self,
        sample_classes: Iterable[Iterable[str]],
        input_sample: Iterable[str],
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
                    count=len(set(c) & input_sample), samples=list(c)
                )
            )

    def __iter__(self):
        return self

    def __next__(self):
        permuted_sample = []
        for ms in self.matched_samples_list:
            permuted_sample += list(
                self.rng.choice(
                    ms.samples, size=ms.count, replace=self.replace
                )
            )
        return permuted_sample
