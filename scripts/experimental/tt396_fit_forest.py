"""Fit the TT396 compact ensemble offline; deployment depends only on NumPy."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def fit():
    with np.load('/tmp/tt396-training.npz') as data:
        x, y, w = data['x'], data['y'], data['weights']
    model = ExtraTreesRegressor(n_estimators=40, max_depth=22, min_samples_leaf=4,
                                max_features=.85, n_jobs=1, random_state=396)
    model.fit(x, y, sample_weight=w)
    roots, left, right, feature, threshold, values = [], [], [], [], [], []
    offset = 0
    for estimator in model.estimators_:
        tree = estimator.tree_
        roots.append(offset)
        left.extend(np.where(tree.children_left < 0, -1, tree.children_left+offset))
        right.extend(np.where(tree.children_right < 0, -1, tree.children_right+offset))
        feature.extend(tree.feature)
        threshold.extend(tree.threshold)
        values.extend(tree.value[:,:,0])
        offset += tree.node_count
    out = Path('artifacts/tt396_direct_forest/policy.npz')
    np.savez_compressed(out, roots=np.int32(roots), left=np.int32(left), right=np.int32(right),
                        feature=np.int16(feature), threshold=np.float32(threshold), values=np.float32(values))
    print('Trained on', len(x), 'physical controls with', offset, 'tree nodes')


if __name__ == '__main__':
    fit()
