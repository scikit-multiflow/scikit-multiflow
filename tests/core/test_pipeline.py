import os

from skmultiflow.lazy import KNNADWINClassifier, KNNClassifier
from skmultiflow.core import Pipeline
from skmultiflow.data import DataStream
from skmultiflow.evaluation import EvaluatePrequential
from skmultiflow.transform import OneHotToCategorical, WindowedStandardScaler

import numpy as np


class FittableScaler(WindowedStandardScaler):
    """Scaler with the ``fit`` method that Pipeline requires from its steps."""

    def fit(self, X, y=None):
        return self.partial_fit(X, y)


class ClassCountAppender:
    """Transformer without ``partial_fit_transform`` that depends on ``classes``."""

    def fit(self, X, y=None):
        return self

    def partial_fit(self, X, y=None, classes=None):
        if classes is not None:
            self.n_classes = len(classes)
        return self

    def transform(self, X):
        return np.column_stack((X, np.full(len(X), self.n_classes)))


class VarPositionalClassesTransform:
    """Transformer whose ``classes`` parameter cannot be passed by keyword."""

    def fit(self, X, y=None):
        return self

    def partial_fit_transform(self, X, y=None, *classes):
        return self.transform(X)

    def transform(self, X):
        return X + 1


def test_pipeline_partial_fit_uses_incremental_transform():
    X = np.array([[1., 10.], [3., 30.], [5., 20.], [7., 60.]])
    y = np.array([0, 1, 0, 1])

    classifier = KNNClassifier(n_neighbors=1)
    pipe = Pipeline([('scaler', FittableScaler()), ('knn', classifier)])
    # The scaler works in place, so each consumer gets its own copy
    pipe.partial_fit(X[:2].copy(), y[:2], classes=[0, 1, 2])
    pipe.partial_fit(X[2:].copy(), y[2:])

    scaler = WindowedStandardScaler()
    expected = np.vstack([scaler.partial_fit_transform(X[:2].copy()),
                          scaler.partial_fit_transform(X[2:].copy())])
    np.testing.assert_allclose(classifier.data_window.features_buffer, expected)
    np.testing.assert_array_equal(classifier.data_window.targets_buffer.ravel(), y)
    assert set(classifier.classes) == {0, 1, 2}


def test_pipeline_partial_fit_forwards_classes_to_supporting_transform():
    X = np.array([[1.], [2.]])
    y = np.array([0, 1])

    classifier = KNNClassifier(n_neighbors=1)
    pipe = Pipeline([('count', ClassCountAppender()), ('knn', classifier)])
    pipe.partial_fit(X, y, classes=[0, 1, 2])

    np.testing.assert_array_equal(classifier.data_window.features_buffer,
                                  [[1., 3.], [2., 3.]])
    assert set(classifier.classes) == {0, 1, 2}


def test_pipeline_partial_fit_skips_classes_not_accepted_as_keyword():
    X = np.array([[1.], [2.]])
    y = np.array([0, 1])

    classifier = KNNClassifier(n_neighbors=1)
    pipe = Pipeline([('shift', VarPositionalClassesTransform()), ('knn', classifier)])
    pipe.partial_fit(X, y, classes=[0, 1, 2])

    np.testing.assert_array_equal(classifier.data_window.features_buffer, X + 1)
    assert set(classifier.classes) == {0, 1, 2}


def test_pipeline(test_path):
    n_categories = 5

    # Load test data generated using:
    # RandomTreeGenerator(tree_random_state=1, sample_random_state=1,
    #                     n_cat_features=n_categories, n_num_features=0)
    test_file = os.path.join(test_path, 'data-one-hot.npz')
    data = np.load(test_file)
    X = data['X']
    y = data['y']
    stream = DataStream(data=X, y=y.astype(np.int))

    # Setup transformer
    cat_att_idx = [[i + j for i in range(n_categories)] for j in range(0, n_categories * n_categories, n_categories)]
    transformer = OneHotToCategorical(categorical_list=cat_att_idx)

    # Set up the classifier
    classifier = KNNADWINClassifier(n_neighbors=2, max_window_size=50, leaf_size=40)
    # Setup the pipeline
    pipe = Pipeline([('one-hot', transformer), ('KNNADWINClassifier', classifier)])
    # Setup the evaluator
    evaluator = EvaluatePrequential(show_plot=False, pretrain_size=10, max_samples=100)
    # Evaluate
    evaluator.evaluate(stream=stream, model=pipe)

    metrics = evaluator.get_mean_measurements()

    expected_accuracy = 0.5555555555555556
    assert np.isclose(expected_accuracy, metrics[0].accuracy_score())

    expected_kappa = 0.11111111111111116
    assert np.isclose(expected_kappa, metrics[0].kappa_score())
    print(pipe.get_info())
    expected_info = "Pipeline: [OneHotToCategorical(categorical_list=[[0, 1, 2, 3, 4], " \
                    "[5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19], " \
                    "[20, 21, 22, 23, 24]]) KNNADWINClassifier(leaf_size=40, " \
                    "max_window_size=50, metric='euclidean', n_neighbors=2)]"
    info = " ".join([line.strip() for line in pipe.get_info().split()])
    assert info == expected_info
