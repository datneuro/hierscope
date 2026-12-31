import numpy as np
import pytest

from hierscope.acquisition import (
    AcquisitionProfile,
    reorder_frame_sequential,
    scramble_frame_sequential,
    suggest_sequential_mode,
)
from hierscope.coloc import block_shuffle, costes_test, manders, pearson
from hierscope.objects import RuleError, build_objects, evaluate_rule, measure_objects, object_positivity
from hierscope.simulate import random_mask, simulate_points, synthetic_stack
from hierscope.spatial import cross_k, fov_association


def test_reorder_roundtrip_and_suggestion():
    arr, _ = synthetic_stack(rng=0)
    scr = scramble_frame_sequential(arr)
    assert not np.array_equal(scr, arr)
    assert np.array_equal(reorder_frame_sequential(scr), arr)
    s_ok = suggest_sequential_mode(arr)
    s_bad = suggest_sequential_mode(scr)
    assert s_ok["suggested"] == "none"
    assert s_bad["suggested"] == "frame"


def test_profile_roundtrip(tmp_path):
    p = AcquisitionProfile(name="stellaris", channels=["nuc", "m1", "m2"], sequential_mode="frame",
                           voxel_size_um=(1.0, 0.284, 0.284))
    f = tmp_path / "p.yaml"
    p.save(f)
    q = AcquisitionProfile.load(f)
    assert q.voxel_size_um == (1.0, 0.284, 0.284) and q.channel_index("m2") == 2
    with pytest.raises(ValueError):
        AcquisitionProfile(sequential_mode="sideways")


def test_rules():
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([1, 0, 1, 0], bool)
    assert evaluate_rule("a & b", {"a": a, "b": b}).tolist() == [True, False, False, False]
    assert evaluate_rule("a | ~b", {"a": a, "b": b}).tolist() == [True, True, False, True]
    with pytest.raises(RuleError):
        evaluate_rule("a + b", {"a": a, "b": b})
    with pytest.raises(RuleError):
        evaluate_rule("__import__('os')", {"a": a})


def test_synthetic_objects_detected():
    arr, gt = synthetic_stack(n_nuclei=10, n_objects=5, n_decoys=4, rng=3)
    vox = (1.0, 0.4, 0.4)
    from hierscope.preprocess import normalize
    from hierscope.segment import threshold

    ch = {n: normalize(arr[i], "minmax") for i, n in enumerate(gt["channels"])}
    masks = {n: ch[n] > threshold(ch[n], "otsu") for n in ch}
    lab = build_objects("m1 & m2 & nuc", masks, vox, min_volume_um3=5.0)
    assert lab.max() == gt["n_objects"]
    df = measure_objects(lab, vox, intensities={"m2": ch["m2"]})
    assert len(df) == gt["n_objects"] and (df.volume_um3 > 5).all()
    assert df.solidity.between(0, 1).all()
    pos = object_positivity(lab, masks["m2"], min_fraction=0.5)
    assert pos.positive.all()


def test_block_shuffle_preserves_values():
    rng = np.random.default_rng(0)
    x = rng.random((6, 12, 12))
    y = block_shuffle(x, (2, 4, 4), rng)
    assert np.allclose(np.sort(x.ravel()), np.sort(y.ravel()))
    # blocks are moved intact: every 2x4x4 block of y equals some block of x
    bx = {x[z:z + 2, i:i + 4, j:j + 4].tobytes() for z in range(0, 6, 2) for i in range(0, 12, 4) for j in range(0, 12, 4)}
    by = {y[z:z + 2, i:i + 4, j:j + 4].tobytes() for z in range(0, 6, 2) for i in range(0, 12, 4) for j in range(0, 12, 4)}
    assert bx == by


def test_coloc_metrics():
    rng = np.random.default_rng(1)
    from scipy.ndimage import gaussian_filter

    base = gaussian_filter(rng.random((8, 48, 48)), (1, 2, 2))
    a = base + 0.01 * rng.random(base.shape)
    b = base + 0.01 * rng.random(base.shape)
    c = gaussian_filter(rng.random((8, 48, 48)), (1, 2, 2))
    mask = np.ones(base.shape, bool)
    assert pearson(a, b, mask) > 0.9
    m1, m2 = manders(a, b, mask)
    assert 0 <= m1 <= 1 and 0 <= m2 <= 1
    vox = (1.0, 0.5, 0.5)
    assert costes_test(a, b, mask, vox, block_um=(2, 2, 2), n_perm=99)["p_costes"] <= 0.02
    assert costes_test(a, c, mask, vox, block_um=(2, 2, 2), n_perm=99)["p_costes"] > 0.02


def test_spatial_association_detects_attraction():
    vox = (1.0, 0.5, 0.5)
    mask = random_mask((12, 80, 80), rng=0)
    rng = np.random.default_rng(5)
    ev, tg = simulate_points(mask, vox, 8, 40, beta=4.0, scale_um=3.0, rng=rng)
    res = fov_association(ev, mask, vox, targets_um=tg, n_sets=199, seed=1)
    assert res["diff"] < 0 and res["p_mc"] < 0.05
    ev0, tg0 = simulate_points(mask, vox, 8, 40, beta=0.0, rng=rng)
    res0 = fov_association(ev0, mask, vox, targets_um=tg0, n_sets=199, seed=1)
    assert abs(res0["z"]) < 4
    k = cross_k(ev, tg, mask, vox, radii=[1, 2, 4, 6], n_sim=19, seed=0)
    # attraction: L above the mask-conditional null over the range of radii
    assert k.L_diff.sum() > 0 and (k.K_obs.iloc[1:] > k.K_null.iloc[1:]).all()


def test_surface_distance_option():
    vox = (1.0, 0.5, 0.5)
    mask = np.ones((10, 40, 40), bool)
    tmask = np.zeros_like(mask)
    tmask[4:6, 18:22, 18:22] = True
    ev = np.array([[5.0, 10.0, 10.0]])
    res = fov_association(ev, mask, vox, target_mask=tmask, distance="surface", n_sets=19, seed=0)
    assert res["n_targets"] == 1 and res["mean_obs"] == pytest.approx(0.0, abs=0.6)


def test_coloc_metrics_thresholded_denominator():
    from hierscope.coloc import coloc_metrics

    rng = np.random.default_rng(0)
    a = rng.random((4, 32, 32))
    b = 0.5 * a + 0.5 * rng.random((4, 32, 32))
    mask = np.ones_like(a, bool)
    whole = coloc_metrics(a, b, mask, (1.0, 0.5, 0.5), n_perm=0)
    thr = coloc_metrics(a, b, mask, (1.0, 0.5, 0.5), n_perm=0, thresholded_denominator=True)
    assert 0 <= whole["m1"] <= 1 and 0 <= thr["m1"] <= 1
    assert thr["m1"] != pytest.approx(whole["m1"])


def test_shift_null_unbiased_for_uniform_density_and_detects_attraction():
    from hierscope.spatial import fov_shift_association, sample_in_mask
    rng = np.random.default_rng(3)
    tissue = np.zeros((12, 60, 60), bool); tissue[:, 5:55, 5:50] = True; tissue[:, 20:30, 20:30] = False
    vox = (1.0, 0.5, 0.5)
    null, attr = [], []
    for k in range(60):
        t = sample_in_mask(tissue, 10, vox, rng)
        e = sample_in_mask(tissue, 30, vox, rng)
        null.append(fov_shift_association(e, tissue, vox, 2.0, targets_um=t, seed=k)["D"])
        near = t[rng.integers(len(t), size=30)] + rng.normal(0, 0.4, (30, 3))
        attr.append(fov_shift_association(near, tissue, vox, 2.0, targets_um=t, seed=k)["D"])
    null, attr = np.array(null), np.array(attr)
    assert abs(null.mean()) < 3 * null.std(ddof=1) / np.sqrt(len(null))
    assert attr.mean() < -0.3


def test_density_scale_recovers_gaussian_smoothing():
    from scipy.ndimage import gaussian_filter
    from hierscope.spatial import density_scale
    rng = np.random.default_rng(1)
    z = gaussian_filter(rng.normal(size=(8, 200, 200)), (2, 10, 10)); z /= z.std()
    L = density_scale(np.exp(z), np.ones_like(z, bool), (1.0, 1.0, 1.0))
    assert 7 < L < 14   # smoothing SD 10 voxels of 1 um


def test_solidity_of_flat_objects_is_missing_not_infinite():
    import warnings

    lab = np.zeros((4, 12, 12), int)
    lab[1, 2:8, 2:8] = 1  # one plane thick
    lab[1:4, 9:12, 9:12] = 2  # a block
    disc = np.zeros((1, 12, 12), int)
    disc[0, 2:8, 2:8] = 1
    disc[0, 2:5, 2:5] = 0  # an L shape in an image of one plane
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stack, plane = measure_objects(lab, (1.0, 0.5, 0.5)), measure_objects(disc, (1.0, 0.5, 0.5))
    assert np.isnan(stack.solidity[0]) and stack.solidity[1] == 1.0
    assert 0.7 < plane.solidity[0] < 1.0
