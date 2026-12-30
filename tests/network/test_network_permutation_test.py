# Standard Library Imports
import functools
import unittest
from collections.abc import Iterable, Mapping

import networkx as nx
import numpy as np

from metworkpy.network import _network_permutation_test
from metworkpy.network._network_permutation_test import (
    _gene_statistic_permutation_test,
    _node_statistic_permutation_test,
)


class TestMatchedSimpleSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(7918273981723)
        # Create the equivalence classes
        cls.sample_classes = [
            {"a", "b", "c", "d"},
            {"e", "f", "g", "h", "i"},
            {"j", "k", "l", "m", "n", "o", "p"},
        ]
        # 2 from first, 3 from second, 4 from third
        cls.input_sample = ["a", "b", "e", "f", "g", "j", "k", "l", "m"]

    def test_exact_iteration(self):
        test_sampler = (
            _network_permutation_test._ExactMatchedSamplerSimpleIter(
                sample_classes=self.sample_classes,
                input_sample=self.input_sample,
                replace=False,
                seed=self.rng,
            )
        )
        for iter, _ in enumerate(test_sampler):
            if iter > 10:
                break
        else:
            assert False, "Failed to iterate 10 times"

    def test_exact_sample_properties(self):
        test_permuter = (
            _network_permutation_test._ExactMatchedSamplerSimpleIter(
                sample_classes=self.sample_classes,
                input_sample=self.input_sample,
                replace=False,
                seed=self.rng,
            )
        )
        # Iterate through, at each step the returned permutation should
        # contain the appropriate number from each class
        for iter, sample in enumerate(test_permuter):
            # Get the number from each equivalence class
            num_first = sum("a" <= e <= "d" for e in sample)
            num_second = sum("e" <= e <= "i" for e in sample)
            num_third = sum("j" <= e <= "p" for e in sample)

            # Check that the sample is the correct length
            self.assertEqual(len(self.input_sample), len(sample))

            # Check that each has the appropriate number
            self.assertEqual(num_first, 2)
            self.assertEqual(num_second, 3)
            self.assertEqual(num_third, 4)

            if iter > 20:
                break
        else:
            assert False, "Failed to iterate 20 times"

    def test_exact_iter_limit(self):
        test_sampler = (
            _network_permutation_test._ExactMatchedSamplerSimpleIter(
                sample_classes=self.sample_classes,
                input_sample=self.input_sample,
                iter_limit=10,
                replace=False,
                seed=self.rng,
            )
        )
        samples = []
        for sample in test_sampler:
            samples.append(len(sample))
        self.assertEqual(len(samples), 10)

    def test_approx_iteration(self):
        test_sampler = (
            _network_permutation_test._ApproxMatchedSamplerSimpleIter(
                sample_classes=self.sample_classes,
                input_sample=self.input_sample,
                iter_limit=10,
                replace=False,
                seed=self.rng,
            )
        )
        for it, sample in enumerate(test_sampler):
            self.assertEqual(len(sample), len(self.input_sample))
        self.assertEqual(it + 1, 10)


class TestMatchedWeightedSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(619287419247)
        # Create the equivalence classes
        cls.sample_classes = [
            {"a", "b", "c", "d"},
            {"e", "f", "g", "h", "i"},
            {"j", "k", "l", "m", "n", "o", "p"},
        ]
        cls.input_sample = {
            "a": 1,
            "b": 1,
            "e": 2,
            "f": 2,
            "g": 2,
            "j": 3,
            "k": 3,
            "l": 3,
            "m": 3,
        }

    def test_iteration(self):

        test_sampler = (
            _network_permutation_test._ExactMatchedSamplerWeightedIter(
                sample_classes=self.sample_classes,
                input_sample=self.input_sample,
                iter_limit=5,
                seed=self.rng,
            )
        )
        sample_list = []
        for sample in test_sampler:
            self.assertIsInstance(sample, dict)
            sample_list.append(sample)
        self.assertEqual(len(sample_list), 5)

    def test_sample_properties(self):

        test_sampler = (
            _network_permutation_test._ExactMatchedSamplerWeightedIter(
                sample_classes=self.sample_classes,
                input_sample=self.input_sample,
                iter_limit=20,
                seed=self.rng,
            )
        )
        for sample in test_sampler:
            # Test that there are the appropriate number from each equivalence class
            # NOTE: Each equivalence class was given a single weight
            self.assertEqual(sum(w == 1 for w in sample.values()), 2)
            self.assertEqual(sum(w == 2 for w in sample.values()), 3)
            self.assertEqual(sum(w == 3 for w in sample.values()), 4)


class TestSimpleSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_size = 5
        cls.sample_from = [chr(ord("a") + i) for i in range(16)]

    def test_sample_iter(self):
        test_iter = _network_permutation_test._SamplerSimpleIter(
            self.sample_from,
            sample_size=self.sample_size,
            replace=False,
            seed=10293,
        )
        for iter, sample in enumerate(test_iter):
            self.assertEqual(len(sample), self.sample_size)
            if iter > 20:
                break
        else:
            assert False, "Failed to iterate 20 times"

    def test_iter_limit(self):
        test_iter = _network_permutation_test._SamplerSimpleIter(
            self.sample_from,
            sample_size=self.sample_size,
            iter_limit=20,
            replace=False,
            seed=10293,
        )
        samples = []
        for sample in test_iter:
            samples.append(len(sample))
        self.assertEqual(len(samples), 20)


class TestWeightedSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(12983102983)
        cls.sample_from = [chr(ord("a") + i) for i in range(16)]
        cls.input_sample = {
            "a": 1,
            "b": 1,
            "e": 2,
            "f": 2,
            "g": 2,
            "j": 3,
            "k": 3,
            "l": 3,
            "m": 3,
        }

    def test_iteration(self):
        test_iter = _network_permutation_test._SamplerWeightedIter(
            self.sample_from,
            input_sample=self.input_sample,
            iter_limit=20,
            seed=self.rng,
        )
        samples = list(test_iter)
        self.assertEqual(len(samples), 20)
        for s in samples:
            self.assertIsInstance(s, dict)
            self.assertEqual(len(s), len(self.input_sample))


class TestDoubleSamplers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Set up and random number generator
        cls.rng = np.random.default_rng(920357)
        # Create some equivalence classes for the matching methods
        cls.sample_classes = [
            {"a", "b", "c", "d"},
            {"e", "f", "g", "h", "i"},
            {"j", "k", "l", "m", "n", "o", "p"},
        ]
        cls.sample_from = list(
            functools.reduce(lambda x, y: set(x) | set(y), cls.sample_classes)
        )

    def test_double_overlap(self):
        test_iter = _network_permutation_test._DoubleSamplerSimpleOverlapIter(
            sample_from=self.sample_from,
            sample_size1=3,
            sample_size2=4,
            item_filter=None,
            iter_limit=20,
            replace=False,
            seed=self.rng,
        )
        for iter, (s1, s2) in enumerate(test_iter):
            self.assertEqual(len(s1), 3)
            self.assertEqual(len(s2), 4)
        self.assertEqual(iter, 19)  # 19 since 0 indexed

    def test_double_no_overlap(self):
        test_iter = (
            _network_permutation_test._DoubleSamplerSimpleNoOverlapIter(
                sample_from=self.sample_from,
                sample_size1=3,
                sample_size2=4,
                item_filter=None,
                iter_limit=20,
                replace=False,
                seed=self.rng,
            )
        )
        for it, (s1, s2) in enumerate(test_iter):
            self.assertEqual(len(s1), 3)  # Expected size
            self.assertEqual(len(s2), 4)  # Expected size
            self.assertEqual(len(set(s1) & set(s2)), 0)  # No Overlap
        self.assertEqual(it, 19)  # 19 since 0 indexed

    def test_exact_matched_overlap(self):
        test_iter = _network_permutation_test._ExactDoubleMatchedSamplerSimpleOverlapIter(
            sample_classes=self.sample_classes,
            input_sample1=[
                "a",
                "g",
                "h",
                "i",
                "l",
                "n",
                "p",
            ],  # Class Counts: 1,3,3
            input_sample2=[
                "c",
                "d",
                "e",
                "f",
                "j",
                "o",
            ],  # Class Counts: 2, 2, 2
            item_filter=None,
            iter_limit=20,
            replace=False,
            seed=self.rng,
        )
        for it, (s1, s2) in enumerate(test_iter):
            self.assertEqual(len(s1), 7)  # Expected size
            self.assertEqual(len(s2), 6)  # Expected size
            # Check the class counts
            # First Sample
            self.assertEqual(sum("a" <= x <= "d" for x in s1), 1)
            self.assertEqual(sum("e" <= x <= "i" for x in s1), 3)
            self.assertEqual(sum("j" <= x <= "p" for x in s1), 3)
            # Second Sample
            self.assertEqual(sum("a" <= x <= "d" for x in s2), 2)
            self.assertEqual(sum("e" <= x <= "i" for x in s2), 2)
            self.assertEqual(sum("j" <= x <= "p" for x in s2), 2)
        self.assertEqual(it, 19)

    def test_exact_matched_no_overlap(self):
        test_iter = _network_permutation_test._ExactDoubleMatchedSamplerSimpleNoOverlapIter(
            sample_classes=self.sample_classes,
            input_sample1=[
                "a",
                "g",
                "h",
                "i",
                "l",
                "n",
                "p",
            ],  # Class Counts: 1,3,3
            input_sample2=[
                "c",
                "d",
                "e",
                "f",
                "j",
                "o",
            ],  # Class Counts: 2, 2, 2
            item_filter=None,
            iter_limit=20,
            replace=False,
            seed=self.rng,
        )
        for it, (s1, s2) in enumerate(test_iter):
            self.assertEqual(len(s1), 7)  # Expected size
            self.assertEqual(len(s2), 6)  # Expected size
            # Check no overlap
            self.assertEqual(len(set(s1) & set(s2)), 0)
            # Check the class counts
            # First Sample
            self.assertEqual(sum("a" <= x <= "d" for x in s1), 1)
            self.assertEqual(sum("e" <= x <= "i" for x in s1), 3)
            self.assertEqual(sum("j" <= x <= "p" for x in s1), 3)
            # Second Sample
            self.assertEqual(sum("a" <= x <= "d" for x in s2), 2)
            self.assertEqual(sum("e" <= x <= "i" for x in s2), 2)
            self.assertEqual(sum("j" <= x <= "p" for x in s2), 2)
        self.assertEqual(it, 19)

    def test_approx_matched_overlap(self):
        test_iter = (
            _network_permutation_test._ApproxDoubleMatchedSamplerSimpleIter(
                sample_classes=self.sample_classes,
                input_sample1=[
                    "a",
                    "g",
                    "h",
                    "i",
                    "l",
                    "n",
                    "p",
                ],  # Class Counts: 1,3,3
                input_sample2=[
                    "c",
                    "d",
                    "e",
                    "f",
                    "j",
                    "o",
                ],  # Class Counts: 2, 2, 2
                item_filter=None,
                iter_limit=20,
                replace=False,
                seed=self.rng,
            )
        )
        for it, (s1, s2) in enumerate(test_iter):
            self.assertEqual(len(s1), 7)  # Expected size
            self.assertEqual(len(s2), 6)  # Expected size
        self.assertEqual(it, 19)


class TestPermutationNodeStatistic(unittest.TestCase):
    def test_unweighted(self):
        num_targets = 5
        rng = np.random.default_rng(987687686545678)
        # Create a test network
        node_list = [
            "a",
            "b",
            "c",
            "d",
            "e",
            "f",
            "g",
            "h",
            "i",
            "j",
            "k",
            "l",
            "m",
            "n",
            "o",
            "p",
            "q",
            "r",
            "s",
            "t",
            "u",
            "v",
            "w",
            "x",
            "y",
            "z",
        ]
        test_network = nx.Graph()
        test_network.add_nodes_from(node_list)

        # Create a node statistic function
        class TestNodeStatistic:
            def __init__(self):
                self.times_called = 0

            def __call__(self, network, targets, **kwargs) -> dict[str, float]:
                self.times_called += 1
                assert isinstance(targets, Iterable), "Incorrect targets type"
                assert len(kwargs) == 0, "Extraneous keyword arguments found"
                assert len(targets) == num_targets, (
                    "Found incorrect number of targets"
                )
                # Sampling without replacement should result in no duplicates
                assert len(set(targets)) == len(targets), (
                    "Found duplicates in target"
                )
                assert isinstance(network, nx.Graph)
                # Just return dummy for testing
                return {n: 1.0 for n in network}

        # Get a random set of nodes
        test_targets = rng.choice(node_list, size=num_targets)

        # Perform permutation test
        test_node_statistic = TestNodeStatistic()
        stat, pval = _node_statistic_permutation_test(
            network=test_network,
            targets=test_targets,
            node_statistic=test_node_statistic,
            n_samples=20,
            alternative="greater",
            replace=False,
            match_degree=False,
            seed=rng,
        )
        self.assertIsInstance(stat, dict)
        self.assertIsInstance(pval, dict)

        # Check that test_node_statistic was called the appropriate number of times
        # should be 21 (1 for getting the statistic, then 20 times for n_samples)
        self.assertEqual(test_node_statistic.times_called, 21)

    def test_weighted(self):
        num_targets = 5
        rng = np.random.default_rng(987687686545678)
        # Create a test network
        node_list = [
            "a",
            "b",
            "c",
            "d",
            "e",
            "f",
            "g",
            "h",
            "i",
            "j",
            "k",
            "l",
            "m",
            "n",
            "o",
            "p",
            "q",
            "r",
            "s",
            "t",
            "u",
            "v",
            "w",
            "x",
            "y",
            "z",
        ]
        test_network = nx.Graph()
        test_network.add_nodes_from(node_list)

        # Create a node statistic function
        class TestNodeStatistic:
            def __init__(self):
                self.times_called = 0

            def __call__(self, network, targets, **kwargs) -> dict[str, float]:
                self.times_called += 1
                assert len(kwargs) == 0, "Extraneous keyword arguments found"
                assert len(targets) == num_targets, (
                    "Found incorrect number of targets"
                )
                # Sampling without replacement should result in no duplicates
                assert len(set(targets.keys())) == len(targets), (
                    "Found duplicates in target"
                )
                assert isinstance(network, nx.Graph)
                # Just return dummy for testing
                return {n: 1.0 for n in network}

        # Get a random set of nodes
        test_targets = {
            k: 1.0 for k in rng.choice(node_list, size=num_targets)
        }

        # Perform permutation test
        test_node_statistic = TestNodeStatistic()
        stat, pval = _node_statistic_permutation_test(
            network=test_network,
            targets=test_targets,
            node_statistic=test_node_statistic,
            n_samples=20,
            alternative="greater",
            replace=False,
            match_degree=False,
            seed=rng,
        )
        self.assertIsInstance(stat, dict)
        self.assertIsInstance(pval, dict)

        # Check that test_node_statistic was called the appropriate number of times
        # should be 21 (1 for getting the statistic, then 20 times for n_samples)
        self.assertEqual(test_node_statistic.times_called, 21)

    def test_match_degree(self):
        num_targets = 5
        rng = np.random.default_rng(987687686545678)
        # Create a test network
        node_list = [
            "a",
            "b",
            "c",
            "d",
            "e",
            "f",
            "g",
            "h",
            "i",
            "j",
            "k",
            "l",
            "m",
            "n",
            "o",
            "p",
            "q",
            "r",
            "s",
            "t",
            "u",
            "v",
            "w",
            "x",
            "y",
            "z",
        ]
        test_network = nx.Graph()
        test_network.add_nodes_from(node_list)
        # Add edges so that a,b,c,d,e,f,g,h,i,j all have degree 1
        test_network.add_edges_from(
            [
                ("a", "b"),
                ("c", "d"),
                ("e", "f"),
                ("g", "h"),
                ("i", "j"),
            ]
        )

        # Create a node statistic function
        class TestNodeStatistic:
            def __init__(self):
                self.times_called = 0
                self.seen_non_initial_target = False

            def __call__(self, network, targets, **kwargs) -> dict[str, float]:
                self.times_called += 1
                assert len(kwargs) == 0, "Extraneous keyword arguments found"
                assert len(targets) == num_targets, (
                    "Found incorrect number of targets"
                )
                # Sampling without replacement should result in no duplicates
                assert len(set(targets)) == len(targets), (
                    "Found duplicates in target"
                )
                # All nodes should have degree 1
                print(targets)
                assert all("a" <= n <= "j" for n in targets), (
                    "Found unmatched target"
                )
                # Check if we have seen a node that is not just the targets
                if any("f" <= n <= "j" for n in targets):
                    self.seen_non_initial_target = True

                assert isinstance(network, nx.Graph)
                # Just return dummy for testing
                return {n: 1.0 for n in network}

        # The targets all have degree 1
        test_targets = [
            "a",
            "b",
            "c",
            "d",
            "e",
        ]

        # Perform permutation test
        test_node_statistic = TestNodeStatistic()
        stat, pval = _node_statistic_permutation_test(
            network=test_network,
            targets=test_targets,
            node_statistic=test_node_statistic,
            n_samples=20,
            alternative="greater",
            replace=False,
            match_degree=True,
            seed=rng,
        )
        self.assertIsInstance(stat, dict)
        self.assertIsInstance(pval, dict)

        # Check that test_node_statistic was called the appropriate number of times
        # should be 21 (1 for getting the statistic, then 20 times for n_samples)
        self.assertEqual(test_node_statistic.times_called, 21)
        # Check that the test_node_statistic function saw something other than
        # just the targets
        self.assertTrue(test_node_statistic.seen_non_initial_target)


class TestPermutationGeneStatistic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_network = nx.Graph()
        cls.test_network.add_nodes_from([chr(i + ord("a")) for i in range(26)])
        # Setting up so g1-g7 are associated with 2 reactions,
        # and remaining genes are associated with 1
        cls.reaction_to_gene_dict = {
            "a": {"g1"},
            "b": {"g1"},
            "c": {"g2"},
            "d": {"g2"},
            "e": {"g3"},
            "f": {"g3"},
            "g": {"g4"},
            "h": {"g4"},
            "i": {"g5"},
            "j": {"g5"},
            "k": {"g6"},
            "l": {"g6"},
            "m": {"g7"},
            "n": {"g7"},
            "o": {"g8"},
            "p": {"g9"},
            "q": {"g10"},
            "r": {"g11"},
            "s": {"g12"},
            "t": {"g13"},
            "u": {"g14"},
            "v": {"g15"},
            "w": {"g16"},
            "x": {"g17"},
            "y": {"g18"},
            "z": {"g19"},
        }

    def test_unweighted(self):
        num_targets = 5
        rng = np.random.default_rng(1234567890)

        # Create a gene statistic function
        class TestGeneStatistic:
            def __init__(self):
                self.times_called = 0

            def __call__(
                self,
                network: nx.Graph | nx.DiGraph,
                targets: Iterable[str],
                reaction_to_gene_dict: dict[str, set[str]],
                **kwargs,
            ) -> dict[str, float]:
                gene_set = functools.reduce(
                    lambda x, y: x | y, reaction_to_gene_dict.values()
                )

                self.times_called += 1
                assert isinstance(targets, Iterable), "Incorrect targets type"
                targets = list(targets)
                assert len(kwargs) == 0, "Extraneous keyword arguments found"
                assert len(targets) == num_targets, (
                    "Found incorrect number of targets"
                )
                # Sampling without replacement should result in no duplicates
                assert len(set(targets)) == len(targets), (
                    "Found duplicates in target"
                )

                # All the targets should be genes
                assert len(set(targets) - gene_set) == 0, (
                    "Found targets which are not genes"
                )
                assert isinstance(network, nx.Graph)
                # Just return dummy for testing
                return {n: 1.0 for n in network}

        # Create a target set
        test_targets = ["g1", "g2", "g3", "g4", "g5"]

        # Perform permutation test
        test_gene_statistic = TestGeneStatistic()
        stat, pval = _gene_statistic_permutation_test(
            gene_statistic=test_gene_statistic,
            network=self.test_network,
            targets=test_targets,
            model=None,
            reaction_to_gene_set_dict=self.reaction_to_gene_dict,
            n_samples=20,
            alternative="greater",
            replace=False,
            match_associated_reaction_count=False,
            seed=rng,
        )

        self.assertIsInstance(stat, dict)
        self.assertIsInstance(pval, dict)

        # Check that test_gene_statistic was called correct number of times
        # Should be 21, (1 for getting the statistic, then 20 times for n_samples)
        self.assertEqual(test_gene_statistic.times_called, 21)

    def test_weighted(self):
        num_targets = 5
        rng = np.random.default_rng(2478392473)

        # Create a gene statistic function
        class TestGeneStatistic:
            def __init__(self):
                self.times_called = 0

            def __call__(
                self,
                network: nx.Graph | nx.DiGraph,
                targets: Mapping[str, float | int],
                reaction_to_gene_dict: dict[str, set[str]],
                **kwargs,
            ) -> dict[str, float]:
                gene_set = functools.reduce(
                    lambda x, y: x | y, reaction_to_gene_dict.values()
                )

                self.times_called += 1
                assert isinstance(targets, dict), "Incorrect targets type"
                assert len(kwargs) == 0, "Extraneous keyword arguments found"
                assert len(targets) == num_targets, (
                    "Found incorrect number of targets"
                )
                # Sampling without replacement should result in no duplicates
                assert len(set(targets.keys())) == len(list(targets.keys())), (
                    "Found duplicates in target"
                )

                # All the targets should be genes
                assert len(set(targets.keys()) - gene_set) == 0, (
                    "Found targets which are not genes"
                )
                assert isinstance(network, nx.Graph)
                # Just return dummy for testing
                return {n: 1.0 for n in network}

        # Create a target set
        test_targets = {
            "g1": 5.0,
            "g2": 5.0,
            "g3": 5.0,
            "g4": 5.0,
            "g5": 5.0,
        }

        # Perform permutation test
        test_gene_statistic = TestGeneStatistic()
        stat, pval = _gene_statistic_permutation_test(
            gene_statistic=test_gene_statistic,
            network=self.test_network,
            targets=test_targets,
            model=None,
            reaction_to_gene_set_dict=self.reaction_to_gene_dict,
            n_samples=20,
            alternative="greater",
            replace=False,
            match_associated_reaction_count=False,
            seed=rng,
        )

        self.assertIsInstance(stat, dict)
        self.assertIsInstance(pval, dict)

        # Check that test_gene_statistic was called correct number of times
        # Should be 21, (1 for getting the statistic, then 20 times for n_samples)
        self.assertEqual(test_gene_statistic.times_called, 21)

    def test_match_associated_reaction_count(self):
        rng = np.random.default_rng(5674832)
        test_targets = ["g1", "g2", "g3"]
        num_targets = len(test_targets)

        # Create a gene statistic function
        class TestGeneStatistic:
            def __init__(self):
                self.times_called = 0

            def __call__(
                self,
                network: nx.Graph | nx.DiGraph,
                targets: Iterable[str],
                reaction_to_gene_dict: dict[str, set[str]],
                **kwargs,
            ) -> dict[str, float]:
                gene_set = functools.reduce(
                    lambda x, y: x | y, reaction_to_gene_dict.values()
                )

                self.times_called += 1
                assert isinstance(targets, list), "Incorrect targets type"
                assert len(kwargs) == 0, "Extraneous keyword arguments found"
                assert len(targets) == num_targets, (
                    "Found incorrect number of targets"
                )
                # Sampling without replacement should result in no duplicates
                assert len(set(targets)) == len(targets), (
                    "Found duplicates in target"
                )

                # All the targets should be genes
                assert len(set(targets) - gene_set) == 0, (
                    "Found targets which are not genes"
                )

                # All the targets should be from g1-g7, since those
                # are the ones associated with 2 reactions each
                assert all("g1" <= g <= "g7" for g in targets), (
                    "Found a gene which doesn't match the associated reaction count"
                )

                assert isinstance(network, nx.Graph)
                # Just return dummy for testing
                return {n: 1.0 for n in network}

        # Perform permutation test
        test_gene_statistic = TestGeneStatistic()
        stat, pval = _gene_statistic_permutation_test(
            gene_statistic=test_gene_statistic,
            network=self.test_network,
            targets=test_targets,
            model=None,
            reaction_to_gene_set_dict=self.reaction_to_gene_dict,
            n_samples=20,
            alternative="greater",
            replace=False,
            match_associated_reaction_count=True,
            seed=rng,
        )

        self.assertIsInstance(stat, dict)
        self.assertIsInstance(pval, dict)

        # Check that test_gene_statistic was called correct number of times
        # Should be 21, (1 for getting the statistic, then 20 times for n_samples)
        self.assertEqual(test_gene_statistic.times_called, 21)

    def test_weighted_match_associated_reaction_count(self):
        rng = np.random.default_rng(5674832)
        test_targets = {"g1": 1.0, "g2": 1.0, "g3": 1.0}
        num_targets = len(test_targets)

        # Create a gene statistic function
        class TestGeneStatistic:
            def __init__(self):
                self.times_called = 0

            def __call__(
                self,
                network: nx.Graph | nx.DiGraph,
                targets: Mapping[str, float | int],
                reaction_to_gene_dict: dict[str, set[str]],
                **kwargs,
            ) -> dict[str, float]:
                gene_set = functools.reduce(
                    lambda x, y: x | y, reaction_to_gene_dict.values()
                )

                self.times_called += 1
                assert isinstance(targets, dict), "Incorrect targets type"
                assert len(kwargs) == 0, "Extraneous keyword arguments found"
                assert len(targets) == num_targets, (
                    "Found incorrect number of targets"
                )
                # Sampling without replacement should result in no duplicates
                assert len(set(targets.keys())) == len(list(targets.keys())), (
                    "Found duplicates in target"
                )

                # All the targets should be genes
                assert len(set(targets.keys()) - gene_set) == 0, (
                    "Found targets which are not genes"
                )

                # All the targets should be from g1-g7, since those
                # are the ones associated with 2 reactions each
                assert all("g1" <= g <= "g7" for g in targets), (
                    "Found a gene which doesn't match the associated reaction count"
                )

                assert isinstance(network, nx.Graph)
                # Just return dummy for testing
                return {n: 1.0 for n in network}

        # Perform permutation test
        test_gene_statistic = TestGeneStatistic()
        stat, pval = _gene_statistic_permutation_test(
            gene_statistic=test_gene_statistic,
            network=self.test_network,
            targets=test_targets,
            model=None,
            reaction_to_gene_set_dict=self.reaction_to_gene_dict,
            n_samples=20,
            alternative="greater",
            replace=False,
            match_associated_reaction_count=True,
            seed=rng,
        )

        self.assertIsInstance(stat, dict)
        self.assertIsInstance(pval, dict)

        # Check that test_gene_statistic was called correct number of times
        # Should be 21, (1 for getting the statistic, then 20 times for n_samples)
        self.assertEqual(test_gene_statistic.times_called, 21)


if __name__ == "__main__":
    unittest.main()
