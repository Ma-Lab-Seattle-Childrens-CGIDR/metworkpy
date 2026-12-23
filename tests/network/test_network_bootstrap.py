# Standard Library Imports
import unittest

import numpy as np

from metworkpy.network import _network_bootstrap


class TestMatchedSampler(unittest.TestCase):
    def test_iteration(self):
        rng = np.random.default_rng(7918273981723)
        # Create the equivalence classes
        sample_classes = [
            {"a", "b", "c", "d"},
            {"e", "f", "g", "h", "i"},
            {"j", "k", "l", "m", "n", "o", "p"},
        ]
        # 2 from first, 3 from second, 4 from third
        input_sample = ["a", "b", "e", "f", "g", "j", "k", "l", "m"]
        test_sampler = _network_bootstrap._MatchedSampleIter(
            sample_classes=sample_classes,
            input_sample=input_sample,
            replace=False,
            seed=rng,
        )
        for iter, _ in enumerate(test_sampler):
            if iter > 10:
                break
        else:
            assert False, "Failed to iterate 10 times"

    def test_basic_iteration(self):
        rng = np.random.default_rng(7918273981723)
        # Create the equivalence classes
        sample_classes = [
            {"a", "b", "c", "d"},
            {"e", "f", "g", "h", "i"},
            {"j", "k", "l", "m", "n", "o", "p"},
        ]
        # 2 from first, 3 from second, 4 from third
        input_sample = ["a", "b", "e", "f", "g", "j", "k", "l", "m"]
        test_permuter = _network_bootstrap._MatchedSampleIter(
            sample_classes=sample_classes,
            input_sample=input_sample,
            replace=False,
            seed=rng,
        )
        # Iterate through, at each step the returned permutation should
        # contain the appropriate number from each class
        for iter, sample in enumerate(test_permuter):
            # Get the number from each equivalence class
            num_first = sum("a" <= e <= "d" for e in sample)
            num_second = sum("e" <= e <= "i" for e in sample)
            num_third = sum("j" <= e <= "p" for e in sample)

            # Check that the sample is the correct length
            self.assertEqual(len(input_sample), len(sample))

            # Check that each has the appropriate number
            self.assertEqual(num_first, 2)
            self.assertEqual(num_second, 3)
            self.assertEqual(num_third, 4)

            if iter > 20:
                break
        else:
            assert False, "Failed to iterate 20 times"

    def test_iter_limit(self):
        rng = np.random.default_rng(7918273981723)
        # Create the equivalence classes
        sample_classes = [
            {"a", "b", "c", "d"},
            {"e", "f", "g", "h", "i"},
            {"j", "k", "l", "m", "n", "o", "p"},
        ]
        # 2 from first, 3 from second, 4 from third
        input_sample = ["a", "b", "e", "f", "g", "j", "k", "l", "m"]
        test_sampler = _network_bootstrap._MatchedSampleIter(
            sample_classes=sample_classes,
            input_sample=input_sample,
            iter_limit=10,
            replace=False,
            seed=rng,
        )
        samples = []
        for sample in test_sampler:
            samples.append(len(sample))
        self.assertEqual(len(samples), 10)


class TestSampler(unittest.TestCase):
    def test_sample_iter(self):
        sample_size = 5
        sample_from = [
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
        ]
        test_iter = _network_bootstrap._SamplerIter(
            sample_from,
            sample_size=sample_size,
            replace=False,
            seed=10293,
        )
        for iter, sample in enumerate(test_iter):
            self.assertEqual(len(sample), sample_size)
            if iter > 20:
                break
        else:
            assert False, "Failed to iterate 20 times"

    def test_iter_limit(self):
        sample_size = 5
        sample_from = [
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
        ]
        test_iter = _network_bootstrap._SamplerIter(
            sample_from,
            sample_size=sample_size,
            iter_limit=20,
            replace=False,
            seed=10293,
        )
        samples = []
        for sample in test_iter:
            samples.append(len(sample))
        self.assertEqual(len(samples), 20)


if __name__ == "__main__":
    unittest.main()
