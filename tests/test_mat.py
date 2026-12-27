from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.io import savemat
from ssmtl.mat import read_cover, read_rf1


class MatTests(unittest.TestCase):
    def test_cover_mat(self):
        d = {}
        for i in range(7):
            item = np.empty((1, 4), object)
            item[0] = [np.ones((14, 54)), np.ones((7, 54)),
                       np.tile(np.arange(7), 2)[:, None], np.arange(7)[:, None]]
            d[str(i)] = item
        with TemporaryDirectory() as td:
            path = Path(td) / 'cover.mat'
            savemat(path, d)
            train, test = read_cover(path)
            self.assertEqual(train[0].shape, (7, 14, 54))
            np.testing.assert_array_equal(test[1], np.eye(7, dtype=bool))

    def test_rf1_mat(self):
        d = {}
        for prefix, n in [('tr', 50), ('te', 12)]:
            d[prefix + '_X'] = np.ones((8, n, 64))
            d[prefix + '_Y'] = np.zeros((8, n, 1))
        with TemporaryDirectory() as td:
            path = Path(td) / 'rf1.mat'
            savemat(path, d)
            train, test = read_rf1(path)
            self.assertEqual(train[0][0].shape, (50, 64))
            self.assertEqual(test[1][4].shape, (12,))
