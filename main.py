import json, math, os, statistics

MEANS = [4.712229, 4.445359, 0.123526, 0.179148, 0.089672, 1.081104, 0.409529, 2.800747, 0.147742, 0.052467, 13.89871, 3.572775, 0.143656, 0.246005, 8.060291, -0.001043, 0.000214]
STDS = [1.546112, 1.429476, 0.204319, 0.414739, 0.537556, 1.931331, 0.173186, 2.470431, 0.287697, 0.029847, 7.748136, 1.581743, 0.35074, 0.255202, 1.31499, 0.01847, 0.004456]
LOG_W = [0.453246, 0.26381, -0.046443, 0.076765, 0.007364, 0.086469, 0.670127, 0.133692, 0.095002, 0.316547, 0.206317, -0.306585, 0.208648, -0.116252, 0.087226, 0.43122, 0.213079]
LOG_B = -4.294898
RIDGE_W = [8.00947, 1.962182, -0.479602, -0.578469, -0.520329, -0.291769, 0.489064, 0.50572, -0.312866, 0.547409, 0.073758, 0.072858, -0.157106, 0.518291, -0.025457, 0.015403, 0.144131, 0.070075]

def slope(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(vals) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in enumerate(vals)) / den

def drift_of(games):
    vals = []
    for g in games:
        if (g.get("visits", 0) or 0) >= 25000:
            dv = g.get("daily_visits", [])
            if len(dv) >= 2:
                vals.append(slope([math.log1p(float(x)) for x in dv]))
    return statistics.median(vals) if vals else 0.0

def game_features(g, drift):
    dv = [float(x) for x in g.get("daily_visits", [])] or [0.0]
    n = len(dv)
    logs = [math.log1p(x) for x in dv]
    mean_all = sum(dv) / n
    recent = dv[-3:] if n >= 3 else dv
    mean_recent = sum(recent) / len(recent)
    s_full = slope(logs)
    last = logs[-7:] if n >= 7 else logs
    s_last = slope(last)
    half = max(1, n // 2)
    s_first = slope(logs[:half]) if half >= 2 else 0.0
    s_second = slope(logs[half:]) if n - half >= 2 else s_full
    curv = s_second - s_first
    mean_first = sum(dv[:half]) / half if half else mean_all
    mean_second = sum(dv[half:]) / (n - half) if n > half else mean_all
    ratio = math.log((mean_second + 1.0) / (mean_first + 1.0))
    up = sum(1 for i in range(1, n) if dv[i] > dv[i - 1]) / (n - 1) if n >= 2 else 0.0
    spike = max(dv) / (mean_all + 1.0) if dv else 0.0
    lead = 0
    for x in dv:
        if x == 0:
            lead += 1
        else:
            break
    visits = float(g.get("visits", 0) or 0)
    fav = float(g.get("favorites", 0) or 0)
    age = float(g.get("days_since_release", 1) or 1)
    return [
        math.log1p(mean_recent), math.log1p(mean_all), s_full, s_last, curv,
        ratio, up, spike, lead / n, fav / visits if visits > 0 else 0.0,
        float(g.get("avg_session_min", 0) or 0), math.log(max(1.0, age)),
        1.0 if age <= 5 else 0.0, visits / 25000.0, math.log1p(visits),
        drift, drift * s_full,
    ]

def rank_norm(scores):
    if len(scores) <= 1:
        return [1.0] * len(scores)
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    out = [0.0] * len(scores)
    for rank, idx in enumerate(order):
        out[idx] = rank / (len(scores) - 1)
    return out

def rank_games(games):
    drift = drift_of(games)
    if drift < -0.016:
        return []
    elig = [g for g in games if (g.get("visits", 0) or 0) < 25000]
    if not elig:
        return []
    ls, rs = [], []
    for g in elig:
        x = game_features(g, drift)
        sx = [(x[i] - MEANS[i]) / STDS[i] for i in range(len(x))]
        ls.append(LOG_B + sum(w * v for w, v in zip(LOG_W, sx)))
        rs.append(RIDGE_W[0] + sum(RIDGE_W[j + 1] * sx[j] for j in range(len(sx))))
    ln = rank_norm(ls)
    rn = rank_norm(rs)
    ens = [0.5 * a + 0.5 * b for a, b in zip(ln, rn)]
    order = sorted(range(len(elig)), key=lambda i: -ens[i])
    if drift < -0.002:
        k = 4
    elif drift < 0.012:
        k = 7
    else:
        k = 10
    return [elig[i]["id"] for i in order[:k]]

def main():
    inp_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(inp_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(inp_dir, name), encoding="utf-8-sig") as f:
                snap = json.load(f)
        except Exception:
            continue
        ranked = rank_games(snap.get("games", []))
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")

if __name__ == "__main__":
    main()
