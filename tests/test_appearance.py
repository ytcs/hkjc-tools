import numpy as np

from hkjc.recon import appearance as A


def _app(n, horses, read, p=0.9):
    """n detections, each reading runner ``read`` with probability p (rest uniform)."""
    H = len(horses)
    q = np.full((n, H), (1.0 - p) / (H - 1))
    q[:, horses.index(read)] = p
    return dict(logp=np.log(q).astype(np.float32), ok=np.ones(n, bool), nos=np.array(horses),
                has_gif=np.ones(H, bool))


def test_cost_is_a_likelihood_ratio_against_the_best_matching_runner():
    horses = [1, 2, 3, 4]
    app = _app(20, horses, 3)
    seg = np.zeros(20, int)
    C = A.costs(app, np.arange(20), seg, 1, horses, np.full(20, 0.97), [np.arange(20)])
    assert abs(C[0, 2]) < 1e-9 and C[0, 0] > 0  # appearance never makes labelling a box cheaper than clutter
    q = np.exp(-C[0] / 2)
    q /= q.sum()  # the tracklet's runner distribution
    assert int(np.argmax(q)) == 2 and q.max() <= 1.0 - A.EPS + A.EPS / len(horses) + 1e-9
    assert C.max() <= 2 * np.log((1 - A.EPS + A.EPS / 4) / (A.EPS / 4)) + 1e-9


def test_repeated_detections_of_one_tracklet_saturate():
    horses = [1, 2, 3, 4]
    one = A.costs(_app(10, horses, 3), np.arange(10), np.zeros(10, int), 1, horses, np.full(10, 0.97),
                  [np.arange(10)])
    many = A.costs(_app(1000, horses, 3), np.arange(1000), np.zeros(1000, int), 1, horses, np.full(1000, 0.97),
                   [np.arange(1000)])
    assert many[0, 2] - one[0, 2] > -1.0  # 100x the detections add about nothing
    # the same 1000 detections cut into segments of one tracklet: one label over all costs what the tracklet costs
    seg = np.minimum(np.arange(1000) // 150, 5)
    cut = A.costs(_app(1000, horses, 3), np.arange(1000), seg, 6, horses, np.full(1000, 0.97), [np.arange(1000)])
    assert np.allclose(cut.sum(0), many[0])


def test_segments_of_a_tracklet_that_changes_avatar_keep_their_own_reads():
    horses = [1, 2, 3, 4]
    app = _app(400, horses, 3)
    app["logp"][200:] = _app(200, horses, 1)["logp"]
    seg = (np.arange(400) >= 200).astype(int)
    C = A.costs(app, np.arange(400), seg, 2, horses, np.full(400, 0.97), [np.arange(400)])
    assert int(np.argmin(C[0])) == 2 and int(np.argmin(C[1])) == 0


def test_a_box_that_is_not_a_horse_or_unscored_says_nothing():
    horses = [1, 2, 3, 4]
    app = _app(20, horses, 3)
    C = A.costs(app, np.arange(20), np.zeros(20, int), 1, horses, np.zeros(20), [np.arange(20)])
    assert np.allclose(C, 0.0)
    app["ok"][:] = False
    C = A.costs(app, np.arange(20), np.zeros(20, int), 1, horses, np.full(20, 0.97), [np.arange(20)])
    assert np.allclose(C, 0.0)


def test_runner_columns_follow_the_cache_numbers_and_rows_follow_det_idx():
    horses = [2, 5, 7]
    app = _app(30, [7, 2, 5], 5)  # cache columns in another order
    app["logp"][:10] = np.log(np.array([0.9, 0.05, 0.05]))  # rows 0-9 read #7
    C = A.costs(app, np.arange(10, 30), np.zeros(20, int), 1, horses, np.full(20, 0.97), [np.arange(20)])
    assert int(np.argmin(C[0])) == horses.index(5)
    C = A.costs(app, np.arange(0, 10), np.zeros(10, int), 1, horses, np.full(10, 0.97), [np.arange(10)])
    assert int(np.argmin(C[0])) == horses.index(7)


def test_load_raises_when_appearance_rows_are_another_dets(tmp_path):
    """appearance.npz rows are dets.npz rows: a file computed from another detection set (other row count or other
    file) must not be read."""
    import hashlib

    import pytest

    dets = tmp_path / "dets.npz"
    np.savez(dets, rows=np.zeros((3, 6)))
    md5 = hashlib.md5(dets.read_bytes()).hexdigest()
    arrays = dict(logp=np.zeros((3, 2)), ok=np.ones(3, bool), nos=np.array([1, 2]), has_gif=np.ones(2, bool))
    np.savez(tmp_path / "ok.npz", n_dets=3, dets_md5=md5, **arrays)
    assert A.load(tmp_path / "ok.npz", dets)["logp"].shape == (3, 2)
    np.savez(tmp_path / "n.npz", n_dets=4, dets_md5=md5, **arrays)
    np.savez(tmp_path / "md5.npz", n_dets=3, dets_md5="0" * 32, **arrays)
    for bad in ("n.npz", "md5.npz"):
        with pytest.raises(ValueError):
            A.load(tmp_path / bad, dets)


# ------------------------------------------------------------------------------------------------------------- producer
def test_palette_is_the_soft_histogram_of_each_crop_cell():
    """The batched palette equals the per-cell soft palette histogram (3 x 2 cells of 16 x 24 px) of each crop."""
    rng = np.random.default_rng(0)
    crops = rng.integers(0, 256, (70, 48, 48, 3), dtype=np.uint8)
    got = A.palette(crops)
    for c, g in zip(crops[[0, 33, 69]], got[[0, 33, 69]]):
        L = A._lab(c)
        ref = np.concatenate([A._palhist(L[16 * r:16 * (r + 1), 24 * q:24 * (q + 1)]) for r in range(3) for q in range(2)])
        assert np.allclose(g, ref, atol=1e-6)
    assert np.allclose((got.reshape(70, 6, 16) ** 2).sum(-1), 1.0, atol=1e-5)


def test_crop_is_a_square_around_the_box_with_zero_padding():
    import cv2

    panel = np.zeros((100, 200, 3), np.uint8)
    panel[40:60, 90:110] = 255
    pad = cv2.copyMakeBorder(panel, A.PAD, A.PAD, A.PAD, A.PAD, cv2.BORDER_CONSTANT)
    c = A.crop48(pad, 100.0, 50.0, 20.0, 20.0)  # a 30 px square: the white box fills its middle two thirds
    assert c.shape == (48, 48, 3) and c[24, 24].tolist() == [255, 255, 255] and c[1, 1].tolist() == [0, 0, 0]
    edge = A.crop48(pad, 2.0, 2.0, 20.0, 20.0)  # off the panel corner: the padding reads black
    assert edge.shape == (48, 48, 3) and edge[0, 0].tolist() == [0, 0, 0]


def test_scores_are_log_probabilities_over_runners_with_a_silk():
    rng = np.random.default_rng(1)
    has = np.array([True, False, True, True])
    ok = np.array([True, True, False, True, True])
    lg = rng.normal(0, 3, (5, 3)).astype(np.float32)
    logp, logit = A.log_softmax_scores(lg, has, ok, 1.3)
    assert np.isnan(logp[:, 1]).all() and np.isnan(logp[2]).all() and np.isnan(logit[2]).all()
    good = np.flatnonzero(ok)
    assert np.allclose(np.exp(logp[good][:, has]).sum(1), 1.0, atol=1e-6)
    assert np.allclose(logit[good][:, has], lg[good])
    assert np.array_equal(np.argmax(logp[good][:, has], 1), np.argmax(lg[good], 1))


def test_saved_ir_reproduces_the_in_memory_model_bitwise(tmp_path):
    """The persisted IR keeps f32 weights: a run reading it gives the first (converting) run's outputs exactly."""
    import pytest

    ov = pytest.importorskip("openvino")
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.ReLU(), torch.nn.Flatten(),
                              torch.nn.Linear(8 * 14 * 14, 16)).eval()
    x = torch.rand(2, 3, 16, 16)
    xml = tmp_path / "toy_b2.xml"
    first = A.ir_model(net, xml, x)
    assert xml.exists() and xml.with_suffix(".bin").exists() and not list(tmp_path.glob("*.tmp.*"))
    again = A.ir_model(net, xml, x)
    core = ov.Core()
    run = lambda m: core.compile_model(m, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})(x.numpy())[0]  # noqa: E731
    assert np.array_equal(run(first), run(again))
