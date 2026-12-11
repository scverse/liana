import pathlib

import numpy as np
import pytest
from anndata import AnnData
from pandas import DataFrame, Series, read_csv
from tests._helpers import get_obs, get_raw_x, get_x

from liana._core._pipe_utils import _get_mean_perms
from liana._core._pipe_utils._get_mean_perms import _get_mat_idx, _get_means_perms, _get_subunit_idx, _perm_pvals
from liana.method.sc._cellphonedb import _cellphonedb_score


@pytest.fixture
def adata(pbmc68k: AnnData) -> AnnData:
    """`pbmc68k_reduced` as the pipe expects it: `.raw` (log-normalised)
    expression in `.X`, labels in `@label`.
    """
    pbmc68k.X = get_raw_x(pbmc68k)
    get_obs(pbmc68k)["@label"] = get_obs(pbmc68k)["bulk_labels"]

    return pbmc68k


@pytest.fixture
def all_defaults(data_dir: pathlib.Path) -> DataFrame:
    """The liana_pipe output obtained with all default parameters."""
    return read_csv(data_dir / "all_defaults.csv", index_col=0)


def test_perms(adata: AnnData) -> None:
    perms = _get_means_perms(
        adata=adata, norm_factor=None, aggregation="mean", n_perms=100, seed=1337, n_jobs=1, verbose=False
    )

    assert perms.shape == (100, 10, 765)


def test_positions(adata: AnnData, all_defaults: DataFrame) -> None:
    ligand_idx, receptor_idx, source_idx, target_idx = _get_mat_idx(adata, all_defaults)

    labels = get_obs(adata)["@label"].cat.categories

    assert set(ligand_idx[all_defaults["ligand"] == "MIF"]) == {740}
    assert set(receptor_idx[all_defaults["receptor"] == "CD4"]) == {465}
    assert set(source_idx[all_defaults["source"] == "Dendritic"]) == {labels.get_loc("Dendritic")}
    assert set(target_idx[all_defaults["target"] == "Dendritic"]) == {labels.get_loc("Dendritic")}


def test_positions_absent_gene(adata: AnnData, all_defaults: DataFrame) -> None:
    unknown = all_defaults.copy()
    unknown.loc[unknown.index[0], "ligand"] = "NOT_A_GENE"

    with pytest.raises(KeyError, match="ligand\\(s\\) absent from `adata.var_names`: NOT_A_GENE"):
        _get_mat_idx(adata, unknown)


def test_perms_are_parallel_invariant(adata: AnnData) -> None:
    serial = _get_means_perms(
        adata=adata, norm_factor=None, aggregation="mean", n_perms=20, seed=1337, n_jobs=1, verbose=False
    )
    parallel = _get_means_perms(
        adata=adata, norm_factor=None, aggregation="mean", n_perms=20, seed=1337, n_jobs=2, verbose=False
    )

    np.testing.assert_array_equal(serial, parallel)


def test_cellchat_perms(adata: AnnData) -> None:
    mat_max = np.float32(get_x(adata).max())  # float32, as the pipeline computes it

    perms = _get_means_perms(
        adata=adata, norm_factor=None, aggregation="trimean", n_perms=100, seed=1337, n_jobs=1, verbose=False
    )

    assert perms.shape == (100, 10, 765)

    desired = np.array(
        [33840.83, 36332.442, 34569.577, 33819.275, 33809.956, 33785.234, 33844.524, 34986.043, 34304.404, 33644.323]
    )
    expected = perms.sum(axis=0).sum(axis=1)

    np.testing.assert_almost_equal(expected, desired, decimal=3)

    perms = _get_means_perms(
        adata=adata, norm_factor=mat_max, aggregation="trimean", n_perms=100, seed=1337, n_jobs=1, verbose=False
    )
    desired = np.array(
        [
            5215.107487,
            5599.082231,
            5327.412358,
            5211.785598,
            5210.349528,
            5206.53966,
            5215.676758,
            5391.592763,
            5286.547464,
            5184.824284,
        ]
    )
    expected = perms.sum(axis=0).sum(axis=1)

    np.testing.assert_almost_equal(expected, desired, decimal=6)


def test_perm_pvals_do_not_depend_on_blocking(
    adata: AnnData, all_defaults: DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocked p-values are the same as reducing the whole `(n_perms, n_interactions)` null at once, for any block size."""
    perms = _get_means_perms(
        adata=adata, norm_factor=None, aggregation="mean", n_perms=23, seed=1337, n_jobs=1, verbose=False
    )
    idx = _get_mat_idx(adata, all_defaults)
    ligand_idx, receptor_idx, source_idx, target_idx = idx
    ligand, receptor = perms[:, source_idx, ligand_idx], perms[:, target_idx, receptor_idx]
    observed = ligand[0]  # any per-interaction reference works; ties are exercised too

    # reference: the whole `(n_perms, n_interactions)` null at once
    def score(lig: np.ndarray, rec: np.ndarray) -> np.ndarray:
        return _cellphonedb_score({"ligand_means": lig, "receptor_means": rec})[0]

    null = score(ligand, receptor)
    expected = (np.greater_equal(null, observed) | np.isclose(null, observed, rtol=1e-6, atol=0.0)).sum(axis=0) / 23

    np.testing.assert_array_equal(_perm_pvals(observed, perms, *idx, score), expected)

    # cap so that 5 permutations fit a block: 23 perms -> blocks of 5, 5, 5, 5, 3
    seen: list[int] = []

    def spy(lig: np.ndarray, rec: np.ndarray) -> np.ndarray:
        seen.append(lig.shape[0])
        return score(lig, rec)

    monkeypatch.setattr(_get_mean_perms, "_MAX_PERM_STAT_ELEMENTS", 5 * ligand_idx.size)
    np.testing.assert_array_equal(_perm_pvals(observed, perms, *idx, spy), expected)
    assert seen == [5, 5, 5, 5, 3]


def _cpdb(lig: np.ndarray, rec: np.ndarray) -> np.ndarray:
    return _cellphonedb_score({"ligand_means": lig, "receptor_means": rec})[0]


def test_perm_pvals_subunit_minimum() -> None:
    """With every subunit given, the null takes their minimum anew in each permutation (CellPhoneDB);
    with the kept subunit only, that subunit's statistic. A hand-built cube with known counts."""
    # genes: 0 ligand, 1 receptor subunit kept (lowest observed), 2 other subunit; labels: 0 sender, 1 receiver
    perms = np.zeros((6, 2, 3))
    perms[:, 0, 0] = 1.0
    perms[:, 1, 1] = [1.0, 3.0, 3.0, 3.0, 0.5, 3.0]
    perms[:, 1, 2] = [5.0, 5.0, 0.2, 0.5, 5.0, 2.0]
    observed = np.array([1.0])  # (1 + 1) / 2
    one = np.array([0])
    fixed = _perm_pvals(observed, perms, one, np.array([1]), one, np.array([1]), _cpdb)
    minimum = _perm_pvals(observed, perms, np.array([[0, 0]]), np.array([[1, 2]]), one, np.array([1]), _cpdb)
    # fixed: receptor 1, 3, 3, 3, 0.5, 3 -> scores reach 1.0 in perms 0, 1, 2, 3, 5
    np.testing.assert_array_equal(fixed, [5 / 6])
    # minimum: 1, 3, 0.2, 0.5, 0.5, 2 -> perms 0, 1, 5
    np.testing.assert_array_equal(minimum, [3 / 6])


def test_perm_pvals_subunit_minimum_single_genes_unchanged(adata: AnnData, all_defaults: DataFrame) -> None:
    """Single-gene interactions get the same p-values whether given as one subunit or as their gene."""
    simple = all_defaults[
        ~all_defaults["ligand_complex"].str.contains("_") & ~all_defaults["receptor_complex"].str.contains("_")
    ]
    perms = _get_means_perms(
        adata=adata, norm_factor=None, aggregation="mean", n_perms=17, seed=7, n_jobs=1, verbose=False
    )
    ligand_idx, receptor_idx, source_idx, target_idx = _get_mat_idx(adata, simple)
    observed = _cpdb(perms[0, source_idx, ligand_idx], perms[0, target_idx, receptor_idx])
    lig_sub = _get_subunit_idx(adata, simple["ligand_complex"], "ligand subunit")
    rec_sub = _get_subunit_idx(adata, simple["receptor_complex"], "receptor subunit")
    np.testing.assert_array_equal(
        _perm_pvals(observed, perms, lig_sub, rec_sub, source_idx, target_idx, _cpdb),
        _perm_pvals(observed, perms, ligand_idx, receptor_idx, source_idx, target_idx, _cpdb),
    )


def test_get_subunit_idx_pads_with_first_subunit(adata: AnnData) -> None:
    names = list(adata.var_names[:3])
    idx = _get_subunit_idx(adata, Series([names[0], "_".join(names)]), "receptor subunit")
    np.testing.assert_array_equal(idx, [[0, 0, 0], [0, 1, 2]])
