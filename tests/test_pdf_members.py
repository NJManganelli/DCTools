import hist
import numpy as np
import pytest

from dctools import collapse_pdf_members, datagroup, pdf_nuisances


def sample(nominal, members, prefix="PDF_eig"):
    """A (channel, systematic, v) histogram: `nominal` per bin, and one Up and mirrored Down label per member.

    `members` is a list of member templates, or a dict {initial state: list of member templates}."""
    h = hist.Hist(hist.axis.StrCategory([], name="channel", growth=True),
                  hist.axis.StrCategory([], name="systematic", growth=True),
                  hist.axis.Regular(len(nominal), 0, len(nominal), name="v"), storage=hist.storage.Weight())
    centers = np.arange(len(nominal)) + 0.5

    def fill(label, values):
        h.fill(channel="ch", systematic=label, v=centers, weight=values)

    fill("nominal", nominal)
    fill("aS_weightUp", nominal)
    fill("aS_weightDown", nominal)
    by_suffix = {f"_{state}": templates for state, templates in members.items()} if isinstance(members, dict) else {"": members}
    for suffix, templates in by_suffix.items():
        for k, values in enumerate(templates, start=1):
            fill(f"{prefix}{k}{suffix}Up", values)
            fill(f"{prefix}{k}{suffix}Down", 2 * np.asarray(nominal) - values)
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


def test_split_members_give_one_pair_per_initial_state_and_the_summed_total():
    nominal = [10.0, 20.0]
    split = {"qqbar": [[11.0, 20.0], [10.0, 22.0]],
             "qg": [[9.0, 20.0], [10.0, 20.0]],
             "gg": [[10.0, 20.0], [10.0, 20.0]]}
    g = group(sample(nominal, split))
    assert set(g.stacked.axes["systematic"]) == {"nominal", "aS_weightUp", "aS_weightDown"} | {
        f"PDF_{name}{d}" for name in ("weight", "qqbar", "qg", "gg") for d in ("Up", "Down")}
    np.testing.assert_allclose(values(g, "PDF_qqbarUp") - values(g, "nominal"), [1.0, 2.0])
    np.testing.assert_allclose(values(g, "PDF_qgDown") - values(g, "nominal"), [-1.0, 0.0])
    np.testing.assert_allclose(values(g, "PDF_ggUp"), values(g, "nominal"))
    # member 1 moves qqbar up and qg down by the same amount: the whole member does not move the first bin
    np.testing.assert_allclose(values(g, "PDF_weightUp") - values(g, "nominal"), [0.0, 2.0])


def test_split_members_are_summed_over_samples_per_state():
    a = sample([10.0], {"qqbar": [[11.0]], "qg": [[10.0]], "gg": [[10.0]]})
    b = sample([10.0], {"qqbar": [[11.0]], "qg": [[13.0]], "gg": [[10.0]]})
    g = group(a, b)
    np.testing.assert_allclose(values(g, "PDF_qqbarUp") - values(g, "nominal"), [2.0])
    np.testing.assert_allclose(values(g, "PDF_qgUp") - values(g, "nominal"), [3.0])
    np.testing.assert_allclose(values(g, "PDF_weightUp") - values(g, "nominal"), [5.0])


def test_split_and_unsplit_members_are_refused():
    a = sample([10.0], {"qqbar": [[11.0]], "qg": [[10.0]], "gg": [[10.0]]})
    b = sample([10.0], [[11.0]])
    with pytest.raises(ValueError, match="split and unsplit"):
        group(a, b)


def test_pdf_nuisances_follow_the_split_option():
    split = group(sample([10.0], {"qqbar": [[11.0]], "qg": [[10.0]], "gg": [[10.0]]}))
    assert pdf_nuisances(split, split=False) == [("pdf", "PDF_weight")]
    assert pdf_nuisances(split, split=True) == [("pdf_qqbar", "PDF_qqbar"), ("pdf_qg", "PDF_qg"), ("pdf_gg", "PDF_gg")]


def test_split_pdf_nuisances_refuse_unsplit_inputs():
    with pytest.raises(ValueError, match="split_pdf"):
        pdf_nuisances(group(sample([10.0], [[11.0]])), split=True)


def test_split_pdf_nuisances_skip_a_group_without_pdf():
    assert pdf_nuisances(group(sample([10.0], [])), split=True) == []
