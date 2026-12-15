"""The truncated SVD fitted on the host from XᵀX gives the exact SVD's projection.

``_TorchTruncatedSVD`` fits small, well-conditioned inputs from the eigenvectors of the
Gram matrix XᵀX on the host and leaves everything else to ``torch.linalg.svd``. Both must
return ``U * S`` with sklearn's ``svd_flip(u_based_decision=True)`` signs.
"""

import numpy as np

from synthefy_nori.inference import preprocess
from synthefy_nori.inference.preprocess import _TorchTruncatedSVD


def _get_exact_truncated_projection(x: np.ndarray, n_components: int) -> np.ndarray:
    """Return ``U * S`` of the exact SVD of ``x``, signed so each U column's largest-|.| entry is positive."""
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    u, s = u[:, :n_components], s[:n_components]
    signs = np.sign(u[np.abs(u).argmax(axis=0), np.arange(n_components)])
    return u * s * signs


def test_host_gram_fit_matches_the_exact_svd():
    x = np.random.default_rng(0).normal(size=(200, 30))
    svd = _TorchTruncatedSVD(n_components=8)

    assert svd._fit_transform_from_host_gram(x) is not None, "a 200 x 30 input is fitted on the host"
    projected = svd.fit_transform(x)

    np.testing.assert_allclose(projected, _get_exact_truncated_projection(x, 8), rtol=0, atol=1e-10)
    np.testing.assert_allclose(svd.transform(x), projected, rtol=0, atol=1e-10)


def test_ill_conditioned_input_runs_the_exact_svd():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 10))
    x[:, 9] = x[:, 8] + 1e-9 * rng.normal(size=200)  # a kept singular value about 1e-8 of the largest
    svd = _TorchTruncatedSVD(n_components=10)

    assert svd._fit_transform_from_host_gram(x) is None
    np.testing.assert_allclose(svd.fit_transform(x), _get_exact_truncated_projection(x, 10), rtol=0, atol=1e-8)


def test_input_above_the_host_limit_runs_the_exact_svd(monkeypatch):
    x = np.random.default_rng(2).normal(size=(200, 30))
    monkeypatch.setattr(preprocess, "_MAX_HOST_SVD_MULTIPLY_ADDS", 200 * 30 * 30 - 1)
    svd = _TorchTruncatedSVD(n_components=8)

    assert svd._fit_transform_from_host_gram(x) is None
    np.testing.assert_allclose(svd.fit_transform(x), _get_exact_truncated_projection(x, 8), rtol=0, atol=1e-10)
