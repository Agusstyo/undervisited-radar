# SPDX-License-Identifier: MIT
"""Undervisited Radar: rank eligible Roblox games by breakout probability.

Pipeline: per-game trajectory features -> robust within-snapshot z-scores
(blended toward population reference stats so tiny snapshots still score)
-> L2 logistic model -> Platt calibration -> regime-aware rescaling of
probabilities toward an estimated breakout count -> abstention on
nothing-weeks -> seeded Monte Carlo choice of list length.
Stdlib only, deterministic, import-safe.
"""
import json
import math
import os
import random
import sys

# ---- fitted constants (LOSO-selected on the 12 practice snapshots) ----
N_FEATURES = 31
WEIGHTS = [0.493017, -0.009407, -0.331237, 0.233388, -0.206929, -1.778794, -0.179871, 0.658978, -0.027189, -0.268596, -0.010612, 0.853989, 0.495126, 0.609123, -1.335928, 0.188354, 0.243398, 0.280639, 0.843788, 0.513755, 0.387851, 0.467906, 0.430017, -0.543221, 0.477769, -0.234364, 0.719894, 1.118593, 0.213482, 0.407525, -0.047070]
INTERCEPT = -4.902780
PLATT_A = 0.925049
PLATT_B = -0.157735
THAT_ALPHA = 3.580362
THAT_BETA = 0.381797
THAT_GAMMA = 34.753485
THAT_DELTA = 0.0
POP_MED = [4.798542, 4.751124, 4.573237, -3.267993, -3.306515, 0.030509, 0.017631, 0.159630, 0.104306, 0.012650, -2.420468, -1.583055, -1.705592, 0.230351, 0.120141, 0.234428, 0.367033, 0.500000, 0.721116, 0.000000, -3.039953, 1.733263, 2.572612, 8.204672, 3.465736, 2.708050, 0.000526, 1.438812, 0.057433, -3.964593, 4.591747]
POP_SCALE = [1.678802, 1.634304, 1.554315, 1.719997, 1.665208, 0.194452, 0.299502, 1.705681, 1.145580, 0.309939, 1.309760, 3.159175, 2.198730, 0.196610, 0.135051, 0.252184, 0.657423, 0.069013, 0.233962, 0.342412, 0.606015, 1.394957, 0.641850, 1.391995, 1.112360, 0.368184, 0.011663, 2.955452, 1.726238, 5.440704, 1.792118]
BLEND_K = 25.0
ABSTAIN_THAT = 0.6
ABSTAIN_MAXP = 0.07
MC_SEED = 20261206
MC_DRAWS = 600
MC_TOP = 40
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000


def _num(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return v


def _game(g):
    """Normalize one raw game dict into safe typed fields."""
    gid = g.get("id")
    if not isinstance(gid, str) or not gid:
        return None
    visits = int(_num(g.get("visits"), 0.0))
    if visits < 0:
        visits = 0
    favorites = int(_num(g.get("favorites"), 0.0))
    if favorites < 0:
        favorites = 0
    session = _num(g.get("avg_session_min"), 0.0)
    if session < 0:
        session = 0.0
    daily_raw = g.get("daily_visits")
    daily = []
    if isinstance(daily_raw, list):
        for v in daily_raw:
            dv = _num(v, 0.0)
            daily.append(dv if dv > 0.0 else 0.0)
    if not daily:
        daily = [0.0]
    age = int(_num(g.get("days_since_release"), 0.0))
    if age < 1:
        age = max(len(daily), 1)
    return {
        "id": gid,
        "visits": visits,
        "favorites": favorites,
        "session": session,
        "age": age,
        "daily": daily,
    }


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    m = len(s) // 2
    if len(s) % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _windows(daily):
    """Return (last3, last_half, first_half, prior) slices of daily."""
    n = len(daily)
    last3 = daily[-3:] if n >= 3 else list(daily)
    half = (n + 1) // 2
    first_half = daily[:half]
    last_half = daily[half:] if n > half else list(daily[-1:])
    prior = daily[:-3] if n > 3 else list(daily)
    return last3, last_half, first_half, prior


def _slope(ys):
    """Least-squares slope of log(y+1) against day index."""
    n = len(ys)
    if n < 2:
        return 0.0
    logs = [math.log(y + 1.0) for y in ys]
    mx = (n - 1) / 2.0
    my = sum(logs) / n
    num = 0.0
    den = 0.0
    for i, lv in enumerate(logs):
        dx = i - mx
        num += dx * (lv - my)
        den += dx * dx
    return num / den if den > 0 else 0.0


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(ys):
    n = len(ys)
    if n < 3:
        return 0.0
    r = _ranks(ys)
    mx = (n + 1) / 2.0
    my = sum(r) / n
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for i in range(n):
        dx = (i + 1) - mx
        dy = r[i] - my
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
    if dx2 <= 0 or dy2 <= 0:
        return 0.0
    return num / math.sqrt(dx2 * dy2)


def _half_ratio(daily):
    _, last_half, first_half, _ = _windows(daily)
    return math.log((_mean(last_half) + 1.0) / (_mean(first_half) + 1.0))


def compute_drift(games):
    """Platform drift from established games; pool growth from eligible."""
    established = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    pool = established if established else games
    drift = _median([_half_ratio(g["daily"]) for g in pool]) if pool else 0.0
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    pool_growth = (
        _median([_slope(g["daily"]) for g in eligible]) if eligible else 0.0
    )
    return drift, pool_growth


def features_for(g, drift):
    """The 27 model features for one normalized game."""
    daily = g["daily"]
    n = len(daily)
    visits = g["visits"]
    last3, last_half, first_half, prior = _windows(daily)
    m3 = _mean(last3)
    m7 = _mean(last_half)
    m_first = _mean(first_half)
    m_prior = _mean(prior)
    m_all = _mean(daily)
    needed = (BREAKOUT_TARGET - visits) / 30.0
    if needed <= 0:
        needed = 1.0
    slope = _slope(daily)
    slope_last = _slope(last_half)
    slope_first = _slope(first_half)
    # 30-day projections
    proj_sustained = m3 * 30.0
    sc = min(max(slope, -0.05), 0.25)
    proj_exp = 0.0
    proj_decay = 0.0
    level_exp = m3
    level_dec = m3
    cum = 0.0
    for d in range(1, 31):
        level_exp *= math.exp(sc)
        proj_exp += level_exp
        cum += sc * (0.5 ** ((d - 1) // 10))
        proj_decay += m3 * math.exp(cum)
    # consistency, measured over the nonzero suffix so leading zeros of
    # young launches do not masquerade as volatility
    first_nz = 0
    while first_nz < n and daily[first_nz] <= 0.0:
        first_nz += 1
    suffix = daily[first_nz:] if first_nz < n else []
    if suffix:
        m_suf = _mean(suffix)
        if m_suf > 0 and len(suffix) > 1:
            var = sum((y - m_suf) ** 2 for y in suffix) / len(suffix)
            cv = math.sqrt(var) / m_suf
        else:
            cv = 0.0
        med = _median(suffix)
        frac_above = sum(1 for y in suffix if y >= med) / len(suffix)
    else:
        cv = 0.0
        frac_above = 0.5
    total = sum(daily)
    max_day = max(daily) if daily else 0.0
    max_share = max_day / total if total > 0 else 0.0
    last3_share = sum(last3) / total if total > 0 else 0.0
    peak_idx = 0
    for i, y in enumerate(daily):
        if y > daily[peak_idx]:
            peak_idx = i
    if max_day <= 0 or peak_idx >= n - 1:
        post_peak = 1.0
    else:
        post_peak = _mean(daily[peak_idx + 1:]) / max_day
    zero_last3 = sum(1 for y in last3 if y <= 0.0)
    nonzero = sum(1 for y in daily if y > 0.0)
    fav = g["favorites"]
    age = g["age"]
    log_m3 = math.log1p(m3)
    proj_decay_log = math.log(max(visits + proj_decay, 1.0) / BREAKOUT_TARGET)
    sess_log = math.log(g["session"] + 0.1)
    feats = [
        math.log1p(m3),
        math.log1p(m7),
        math.log1p(m_all),
        math.log((m3 + 0.5) / needed),
        math.log((m7 + 0.5) / needed),
        slope,
        slope_last,
        math.log((m7 + 1.0) / (m_first + 1.0)),
        math.log((m3 + 1.0) / (m_prior + 1.0)),
        slope_last - slope_first,
        math.log(max(visits + proj_sustained, 1.0) / BREAKOUT_TARGET),
        math.log(max(visits + proj_exp, 1.0) / BREAKOUT_TARGET),
        proj_decay_log,
        cv,
        max_share,
        last3_share,
        _spearman(daily),
        frac_above,
        post_peak,
        float(zero_last3),
        math.log((fav + 1.0) / (visits + 1.0)),
        math.log1p(fav / max(age, 1)),
        sess_log,
        math.log(max(visits, 1)),
        min(math.log(max(age, 1)), math.log(60.0)),
        math.log1p(nonzero),
        slope * drift,
        # interactions: launch strength and growth-at-scale
        log_m3 - math.log(age + 1.0),
        slope_last * log_m3,
        proj_decay_log * sess_log,
        log_m3 * (min(nonzero, 4) / 4.0),
    ]
    return feats


def _pct(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    idx = q * (len(sorted_xs) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = idx - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def _robust_scale(col, med):
    """MAD scale with a percentile-spread floor for degenerate columns."""
    mad = _median([abs(v - med) for v in col])
    scale = 1.4826 * mad
    srt = sorted(col)
    spread = (_pct(srt, 0.85) - _pct(srt, 0.15)) / 2.07
    return max(scale, spread)


def _zscore_rows(rows, pop_med, pop_scale, blend_k):
    """Robust z-scores per column, blended toward population stats."""
    if not rows:
        return []
    n = len(rows)
    ncol = len(rows[0])
    meds = []
    scales = []
    for c in range(ncol):
        col = [r[c] for r in rows]
        med = _median(col)
        scale = _robust_scale(col, med)
        w = n / (n + blend_k)
        med_b = w * med + (1.0 - w) * pop_med[c]
        scale_b = w * scale + (1.0 - w) * pop_scale[c]
        meds.append(med_b)
        scales.append(scale_b)
    out = []
    for r in rows:
        zr = []
        for c in range(ncol):
            if scales[c] > 1e-12:
                z = (r[c] - meds[c]) / scales[c]
            else:
                z = 0.0
            if z > 4.0:
                z = 4.0
            elif z < -4.0:
                z = -4.0
            zr.append(z)
        out.append(zr)
    return out


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _params(override):
    p = {
        "weights": WEIGHTS,
        "intercept": INTERCEPT,
        "platt_a": PLATT_A,
        "platt_b": PLATT_B,
        "that": (THAT_ALPHA, THAT_BETA, THAT_GAMMA, THAT_DELTA),
        "pop_med": POP_MED,
        "pop_scale": POP_SCALE,
        "blend_k": BLEND_K,
        "abstain_that": ABSTAIN_THAT,
        "abstain_maxp": ABSTAIN_MAXP,
    }
    if override:
        p.update(override)
    return p


def predict(snapshot, override=None):
    """Run the probability pipeline; return ranking details."""
    p = _params(override)
    raw_games = snapshot.get("games") if isinstance(snapshot, dict) else None
    games = []
    if isinstance(raw_games, list):
        for g in raw_games:
            if isinstance(g, dict):
                ng = _game(g)
                if ng is not None:
                    games.append(ng)
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    result = {
        "eligible_ids": [g["id"] for g in eligible],
        "order": [],
        "p": {},
        "p_prime": {},
        "t_hat": 0.0,
        "drift": 0.0,
        "pool_growth": 0.0,
        "scores": {},
    }
    if not eligible:
        return result
    drift, pool_growth = compute_drift(games)
    result["drift"] = drift
    result["pool_growth"] = pool_growth
    rows = [features_for(g, drift) for g in eligible]
    zrows = _zscore_rows(rows, p["pop_med"], p["pop_scale"], p["blend_k"])
    w = p["weights"]
    probs = {}
    scores = {}
    for g, zr in zip(eligible, zrows):
        s = p["intercept"] + sum(wi * zi for wi, zi in zip(w, zr))
        scores[g["id"]] = s
        probs[g["id"]] = _sigmoid(p["platt_a"] * s + p["platt_b"])
    alpha, beta, gamma, delta = p["that"]
    sum_p = sum(probs.values())
    t_hat = alpha + beta * sum_p + gamma * drift + delta * pool_growth
    t_hat = min(max(t_hat, 0.0), 18.0)
    p_prime = {}
    if sum_p > 0:
        factor = t_hat / sum_p
        for gid, pv in probs.items():
            p_prime[gid] = min(pv * factor, 0.97)
        # one renormalization pass toward t_hat
        sum_pp = sum(p_prime.values())
        if sum_pp > 0 and t_hat > 0:
            f2 = t_hat / sum_pp
            for gid in p_prime:
                p_prime[gid] = min(p_prime[gid] * f2, 0.97)
    else:
        p_prime = dict(probs)
    # p' ties created by the 0.97 cap fall back to raw calibrated p
    order = sorted(p_prime.keys(), key=lambda gid: (-p_prime[gid], -probs[gid], gid))
    result["order"] = order
    result["p"] = probs
    result["p_prime"] = p_prime
    result["t_hat"] = t_hat
    result["scores"] = scores
    return result


_RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
_RANK_W_PREFIX = [0.0]
for _wv in _RANK_W:
    _RANK_W_PREFIX.append(_RANK_W_PREFIX[-1] + _wv)


def _choose_k(p_sorted):
    """Seeded Monte Carlo: list length maximizing expected score."""
    top = p_sorted[:MC_TOP]
    if not top:
        return 0
    rng = random.Random(MC_SEED)
    totals = [0.0] * 11
    for _ in range(MC_DRAWS):
        hits = [rng.random() < pv for pv in top]
        t = sum(hits)
        earned = 0.0
        for k in range(0, 11):
            if k > 0 and k - 1 < len(hits) and hits[k - 1]:
                earned += _RANK_W[k - 1]
            if t == 0:
                score = 1.0 if k == 0 else 0.0
            else:
                denom = _RANK_W_PREFIX[max(k, min(t, 10))]
                score = earned / denom if denom > 0 else 0.0
            totals[k] += score
    best_k = 0
    best_v = totals[0]
    for k in range(1, 11):
        if totals[k] > best_v:
            best_v = totals[k]
            best_k = k
    return best_k


def solve(snapshot, override=None):
    """Return the final ranked id list for one snapshot."""
    p = _params(override)
    pred = predict(snapshot, override)
    order = pred["order"]
    if not order:
        return []
    p_prime = pred["p_prime"]
    max_p = max(p_prime.values()) if p_prime else 0.0
    if pred["t_hat"] < p["abstain_that"] or max_p < p["abstain_maxp"]:
        return []
    p_sorted = [p_prime[gid] for gid in order]
    k = _choose_k(p_sorted)
    return order[:k]


def _solve_bytes(raw):
    try:
        data = json.loads(raw.decode("utf-8-sig"))
        ranked = solve(data)
    except Exception:
        ranked = []
    return json.dumps({"ranked": ranked}).encode("utf-8")


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "rb") as fh:
            raw = fh.read()
        out = _solve_bytes(raw)
        with open(argv[2], "wb") as fh:
            fh.write(out)
        return 0
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            os.makedirs("/output", exist_ok=True)
            for name in names:
                stem = name[:-3]
                try:
                    with open(os.path.join(in_dir, name), "rb") as fh:
                        raw = fh.read()
                    out = _solve_bytes(raw)
                except Exception:
                    out = b'{"ranked": []}'
                with open(os.path.join("/output", stem + ".out"), "wb") as fh:
                    fh.write(out)
            return 0
    raw = sys.stdin.buffer.read()
    sys.stdout.buffer.write(_solve_bytes(raw))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
