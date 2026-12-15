import decoupler as dc
import numpy as np
import pandas as pd
import pytest

from liana.resource import select_resource
from liana.resource._resource_utils import generate_lr_geneset


@pytest.mark.network
def test_generate_lr_resource() -> None:
    """Test generate_lr_resource."""
    # load data
    net = dc.op.progeny(top=1000, organism="human", thr_padj=1)
    resource = select_resource("consensus")
    lr_net = generate_lr_geneset(resource, net)
    assert set(lr_net.columns) == {"interaction", "weight", "source"}
    assert lr_net.shape[0] == 170
    assert lr_net["interaction"].nunique() == 153
    assert lr_net["source"].nunique() == 14
    assert np.isclose(lr_net[lr_net["interaction"] == "LAMB3^ITGAV_ITGB8"]["weight"].to_numpy()[0], 3.62299, atol=1e-5)


@pytest.mark.network
def test_generate_nondefault_lr_resource() -> None:
    """Test generate_lr_resource."""
    # load data
    net = dc.op.progeny(top=1000, organism="human")
    net.drop(columns=["weight"], inplace=True)
    net.rename(columns={"source": "tf", "target": "genesymbol"}, inplace=True)

    resource = select_resource("consensus")

    lr_net = generate_lr_geneset(resource, net, source="tf", weight=None, target="genesymbol")
    assert lr_net.shape[0] == 250
    assert "weight" not in lr_net.columns


def test_generate_lr_geneset_deduplicates_net() -> None:
    """A duplicated `net` row used to inflate the subunit count and drop the interaction entirely."""
    resource = pd.DataFrame({"ligand": ["LGALS9"], "receptor": ["PTPRC"]})
    net = pd.DataFrame(
        {
            "source": ["pathA", "pathA", "pathA"],
            "target": ["LGALS9", "PTPRC", "PTPRC"],
            "weight": [1.0, 1.0, 1.0],
        }
    )

    lr_net = generate_lr_geneset(resource, net)

    assert lr_net["interaction"].tolist() == ["LGALS9^PTPRC"]
    assert lr_net["weight"].tolist() == [1.0]

    # a duplicate that disagrees on the weight is ambiguous, not redundant
    net.loc[net.index[-1], "weight"] = -1.0
    with pytest.raises(ValueError, match="disagree on 'weight'"):
        generate_lr_geneset(resource, net)


def test_generate_lr_geneset_custom_weight_column() -> None:
    """Custom `weight` column names must be forwarded to `_assign_entity_weights`."""
    resource = pd.DataFrame({"ligand": ["LGALS9", "THY1"], "receptor": ["PTPRC", "ITGA1_ITGB1"]})
    net = pd.DataFrame(
        {
            "source": ["pathA", "pathA", "pathB", "pathB", "pathB"],
            "target": ["LGALS9", "PTPRC", "THY1", "ITGA1", "ITGB1"],
            "mor": [1.0, 3.0, -2.0, -4.0, -6.0],
        }
    )

    lr_net = generate_lr_geneset(resource, net, weight="mor").sort_values("source").reset_index(drop=True)

    assert list(lr_net.columns) == ["source", "interaction", "mor"]
    assert lr_net["interaction"].tolist() == ["LGALS9^PTPRC", "THY1^ITGA1_ITGB1"]
    np.testing.assert_allclose(lr_net["mor"].to_numpy(), [2.0, -3.5])

    # if a column literally named "weight" also exists, `weight="mor"` must still use "mor"
    net_with_decoy = net.assign(weight=99.0)
    lr_net_decoy = (
        generate_lr_geneset(resource, net_with_decoy, weight="mor").sort_values("source").reset_index(drop=True)
    )
    np.testing.assert_allclose(lr_net_decoy["mor"].to_numpy(), [2.0, -3.5])
