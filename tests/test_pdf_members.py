import hist
import numpy as np
import pytest

from dctools import collapse_pdf_members, datagroup


def sample(nominal, members, prefix="PDF_eig"):
    """A (channel, systematic, v) histogram: `nominal` per bin, and one Up and mirrored Down label per member."""
    h = hist.Hist(hist.axis.StrCategory([], name="channel", growth=True),
                  hist.axis.StrCategory([], name="systematic", growth=True),
                  hist.axis.Regular(len(nominal), 0, len(nominal), name="v"), storage=hist.storage.Weight())
    centers = np.arange(len(nominal)) + 0.5

    def fill(label, values):
        h.fill(channel="ch", systematic=label, v=centers, weight=values)

    fill("nominal", nominal)
    fill("aS_weightUp", nominal)
    fill("aS_weightDown", nominal)
    for k, values in enumerate(members, start=1):
        fill(f"{prefix}{k}Up", values)
        fill(f"{prefix}{k}Down", 2 * np.asarray(nominal) - values)
    return h


def group(*hists):
    return datagroup({f"s{i}": {"hist": h, "sumw": 1.0} for i, h in enumerate(hists)},
                     observable="v", name="g", channel="ch", ptype="data")


def values(g, label):
    return g.stacked[{"systematic": label}].values()


def test_hessian_members_are_summed_over_samples_before_the_quadrature():
    a = sample([10.0, 20.0], [[11.0, 20.0], [10.0, 18.0]])
    b = sample([10.0, 20.0], [[9.0, 20.0], [10.0, 23.0]])
    g = group(a, b)
    np.testing.assert_allclose(values(g, "PDF_weightUp") - values(g, "nominal"), [0.0, 1.0])
    np.testing.assert_allclose(values(g, "PDF_weightDown") - values(g, "nominal"), [0.0, -1.0])


def test_member_labels_are_replaced_by_one_pdf_pair():
    g = group(sample([10.0, 20.0], [[11.0, 21.0]]))
    labels = set(g.stacked.axes["systematic"])
    assert labels == {"nominal", "aS_weightUp", "aS_weightDown", "PDF_weightUp", "PDF_weightDown"}
    np.testing.assert_allclose(g.stacked[{"systematic": "PDF_weightUp"}].variances(),
                               g.stacked[{"systematic": "nominal"}].variances())


def test_sample_without_members_contributes_its_nominal():
    with_pdf = sample([10.0, 20.0], [[12.0, 20.0]])
    without_pdf = sample([5.0, 5.0], [])
    g = group(with_pdf, without_pdf)
    np.testing.assert_allclose(values(g, "nominal"), [15.0, 25.0])
    np.testing.assert_allclose(values(g, "PDF_weightUp"), [17.0, 25.0])


def test_replicas_use_their_standard_deviation():
    replicas = [[10.0 + d, 20.0] for d in (-2.0, 0.0, 2.0)]
    g = group(sample([10.0, 20.0], replicas, prefix="PDF_rep"))
    np.testing.assert_allclose(values(g, "PDF_weightUp"), [12.0, 20.0])


def test_mixed_hessian_and_replica_members_are_refused():
    a = sample([10.0], [[11.0]])
    b = sample([10.0], [[11.0]], prefix="PDF_rep")
    with pytest.raises(ValueError, match="mix Hessian and replica"):
        group(a, b)


def test_histogram_without_members_is_unchanged():
    h = sample([10.0], [])[{"channel": "ch"}]
    assert collapse_pdf_members(h) is h
