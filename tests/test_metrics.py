import numpy as np

from sepsis_ews import metrics as M


def _random_cohort(rng, n_pat=80):
    labels, preds, rows = [], [], []
    for i in range(n_pat):
        n = int(rng.integers(5, 60))
        y = np.zeros(n, int)
        if rng.random() < 0.35:
            y[int(rng.integers(0, n)):] = 1
        p = rng.random(n)
        labels.append(y); preds.append(p)
        ts = (np.argmax(y) + 6) if y.any() else np.nan
        rows.append((np.arange(n), np.full(n, ts), np.full(n, int(y.any())), p))
    t = np.concatenate([r[0] for r in rows]); ts = np.concatenate([r[1] for r in rows])
    sep = np.concatenate([r[2] for r in rows]); s = np.concatenate([r[3] for r in rows])
    return labels, preds, t, ts, sep, s


def test_vectorised_utility_matches_official_scorer():
    rng = np.random.default_rng(7)
    labels, preds, t, ts, sep, s = _random_cohort(rng)
    tab = M.utility_table(t, ts, sep)
    for thr in (0.2, 0.5, 0.8, 0.95):
        ours = M.normalized_utility(tab, s >= thr)
        ref = M.official_normalized_utility(labels, [p >= thr for p in preds])
        assert abs(ours - ref) < 1e-9


def test_utility_bounds():
    rng = np.random.default_rng(3)
    labels, preds, t, ts, sep, s = _random_cohort(rng)
    tab = M.utility_table(t, ts, sep)
    assert abs(M.normalized_utility(tab, np.zeros_like(s, bool))) < 1e-12
    best = sep.astype(bool) & (t - ts >= -12) & (t - ts <= 3)
    assert abs(M.normalized_utility(tab, best) - 1.0) < 1e-9


def test_net_benefit_treat_all_matches_formula():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0]); p = np.linspace(0.1, 0.9, 8)
    nb, nb_all = M.net_benefit(y, p, [0.2])
    assert np.isclose(nb_all[0], y.mean() - (1 - y.mean()) * 0.25)


def test_lead_time_and_sensitivity():
    pid = np.array([1] * 10 + [2] * 10)
    t = np.r_[np.arange(10), np.arange(10)]
    sep = np.r_[np.ones(10), np.zeros(10)]
    ts = np.r_[np.full(10, 8.0), np.full(10, np.nan)]
    alert = np.zeros(20, bool); alert[5] = True; alert[15] = True
    r = M.alert_stats(pid, t, alert, sep, ts)
    assert r["patient_sensitivity_by_onset"] == 1.0
    assert r["median_lead_h"] == 3.0
    assert r["nonseptic_patients_alerted"] == 1.0


def test_utility_anchor_values_from_challenge_definition():
    """Hand-checked anchors (Reyna et al. 2020, Fig. 2): TP utility 0 at -12 h, +1 at -6 h, 0 at +3 h;
    FN utility 0 up to -6 h and -2 at +3 h; FP -0.05; rows after +3 h score 0."""
    ts = 20.0
    t = np.array([8, 14, 23, 17, 23, 30], float)  # d = -12, -6, +3, -3, +3, +10
    tab = M.utility_table(t, np.full(6, ts), np.ones(6))
    assert np.allclose(tab.u_pos[[0, 1, 2]], [0.0, 1.0, 0.0])
    assert np.isclose(tab.u_neg[3], -2 / 3) and np.isclose(tab.u_neg[4], -2.0)
    assert tab.u_pos[5] == 0 and tab.u_neg[5] == 0
    non = M.utility_table(np.arange(3.0), np.full(3, np.nan), np.zeros(3))
    assert np.allclose(non.u_pos, -0.05) and np.allclose(non.u_neg, 0)
    # direct port agrees on a septic stay: miss everything after first label
    y = np.r_[np.zeros(10), np.ones(10)].astype(int)
    assert np.isclose(M.official_patient_utility(y, np.zeros(20)), sum(-2 / 9 * (d + 6) for d in range(-5, 4)))


def test_matches_worked_example_in_official_scorer():
    """evaluate_sepsis_score.py documents: labels [0,0,0,0,1,1], predictions [0,0,1,1,1,1] -> 3.388888888888889."""
    labels = np.array([0, 0, 0, 0, 1, 1]); preds = np.array([0, 0, 1, 1, 1, 1])
    assert np.isclose(M.official_patient_utility(labels, preds), 3.388888888888889)
    tab = M.utility_table(np.arange(6.0), np.full(6, 10.0), np.ones(6))
    assert np.isclose(np.where(preds.astype(bool), tab.u_pos, tab.u_neg).sum(), 3.388888888888889)
