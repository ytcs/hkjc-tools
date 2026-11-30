"""Tests for TV broadcast running-order bar extraction and legend merging."""

from __future__ import annotations

import numpy as np

from hkjc.recon import tvfeed
from hkjc.recon.core.orders import ListRows


def test_tv_bar_merge_modes_and_mask():
    horses = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    tv_ts = np.arange(6.0, 40.1, 0.5)
    tv_bar = np.column_stack([tv_ts, np.tile(np.arange(1, 9), (len(tv_ts), 1))])
    tv_lr = tvfeed.tv_bar_to_list_rows(tv_bar, horses)
    assert len(tv_lr.tau) == len(tv_ts)
    assert np.allclose(tv_lr.rate, tvfeed.TV_ROW_RATE)

    empty_ren = ListRows(np.zeros(0), np.zeros((0, 8), int), np.zeros(0, bool), np.zeros(0, bool))
    m1, info1 = tvfeed.merge_legend_with_tv(empty_ren, tv_lr, horses)
    assert info1["mode"] == "tv_only_disc" and len(m1.tau) == len(tv_lr.tau)

    ren_ts = np.arange(14.0, 50.0, 0.1)
    ren_sl = np.tile(np.arange(8), (len(ren_ts), 1))
    ren_ok = ListRows(ren_ts, ren_sl, np.ones(len(ren_ts), bool), np.zeros(len(ren_ts), bool))
    m2, info2 = tvfeed.merge_legend_with_tv(ren_ok, tv_lr, horses)
    assert info2["mode"] == "tv_prerender_plus_render"
    assert info2["agree"] > 0.99
    assert info2["tv_used"] > 10
    assert m2.tau.min() < 10.0
    assert len(m2.tau) == info2["tv_used"] + len(ren_ok.tau)

    ren_bad_sl = np.tile(np.arange(7, -1, -1), (len(ren_ts), 1))
    ren_bad = ListRows(ren_ts, ren_bad_sl, np.ones(len(ren_ts), bool), np.zeros(len(ren_ts), bool))
    m3, info3 = tvfeed.merge_legend_with_tv(ren_bad, tv_lr, horses)
    assert info3["mode"] == "tv_replaces_corrupt_render"
    assert info3["agree"] < 0.1
    assert len(m3.tau) == len(tv_lr.tau)
    assert m3.tau.max() <= tv_lr.tau.max()

    ren_mod_sl = np.tile(np.array([0, 3, 2, 1, 4, 6, 5, 7]), (len(ren_ts), 1))
    ren_mod = ListRows(ren_ts, ren_mod_sl, np.ones(len(ren_ts), bool), np.zeros(len(ren_ts), bool))
    m3b, info3b = tvfeed.merge_legend_with_tv(ren_mod, tv_lr, horses)
    assert info3b["mode"] == "tv_replaces_corrupt_render"
    assert 0.80 < info3b["agree"] < tvfeed.CORRUPT_AGREE_THR
    assert len(m3b.tau) == len(tv_lr.tau)

    masked_tv = tvfeed.tv_bar_to_list_rows(tv_bar, horses, keep_fn=lambda tau: tau < 15.0)
    assert len(masked_tv.tau) > 0 and (masked_tv.tau < 15.0).all()
