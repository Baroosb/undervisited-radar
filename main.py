"""Undervisited Radar: rank the games likeliest to break out.

Two models are fitted on the kit's twelve practice snapshots (which
ship their outcomes): a logistic regression on the breakout label
and a ridge regression on the log of the 30-day gain. Each eligible
game (visits under 25,000) is scored by both, the two rankings are
averaged, and the top of the averaged ranking is returned.

The week itself is read first: the median daily-visits trend of the
established games (25,000+ visits) is the platform drift. In the
practice data a drift under -0.016 only ever occurs in weeks where
nothing breaks out, so those weeks get an empty list; quieter weeks
get fewer picks than viral ones, because every wrong pick dilutes
the score.
"""
import json
import math
import os

LOGIT_W = [0.2501, 0.1792, -0.059, 0.1257, 0.0261, 0.4054, -0.0999,
           0.0472, 0.2165, 0.1505, -0.1624, -0.0817, 0.2411, 0.0603,
           0.0552, 0.023, 0.023, 0.2559, 0.1751, 0.1684]
LOGIT_B = -3.8417
RIDGE_W = [0.7384, -0.0066, -0.6145, -0.0724, -0.3941, 0.5499,
           -0.0858, 0.5952, 0.0645, 0.045, -0.0733, -0.0831, 0.765,
           0.0412, 0.1015, 0.5366, -0.0229, 0.1673, 0.0598, 0.0012]
RIDGE_YM = 8.0095
RIDGE_SIGMA = 0.7314
MU = [4.7122, 4.6248, 0.1235, 0.1369, 0.0534, 0.4095, 2.114, 0.1477,
      0.0525, 0.6949, 3.6517, 0.246, -3.3336, 0.0651, 0.0834, 0.1652,
      0.1323, -0.0195, 0.0045, 0.3523]
SD = [1.5461, 1.5022, 0.2043, 0.2979, 0.3134, 0.1732, 2.7017, 0.2877,
      0.0298, 0.3874, 1.4809, 0.2552, 1.579, 0.1316, 0.1662, 0.3713,
      0.3044, 0.3694, 0.0891, 0.3413]


def slope_of(ys):
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxy = 0.0
    sxx = 0.0
    for x, y in enumerate(ys):
        sxy += (x - mx) * (y - my)
        sxx += (x - mx) ** 2
    return sxy / sxx if sxx else 0.0


def med(a):
    a = sorted(a)
    return a[len(a) // 2] if a else 0.0


def week_ctx(games):
    big = []
    small = []
    for g in games:
        s = slope_of([math.log1p(v) for v in g['daily_visits']])
        if g['visits'] >= 25000:
            big.append(s)
        else:
            small.append(s)
    t0 = sum(sum(g['daily_visits'][:3]) for g in games)
    t1 = sum(sum(g['daily_visits'][-3:]) for g in games)
    return med(big), med(small), t1 / max(1, t0)


def feats(g, ctx):
    dv = g['daily_visits']
    n = len(dv)
    ys = [math.log1p(v) for v in dv]
    s14 = slope_of(ys)
    k = min(7, n)
    s7 = slope_of(ys[-k:])
    s_first = slope_of(ys[:k])
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-k:]) / float(k)
    mx_d = max(dv)
    lead0 = 0
    for v in dv:
        if v == 0:
            lead0 += 1
        else:
            break
    up = sum(1 for i in range(1, n) if dv[i] > dv[i - 1]) / (n - 1)
    fav_r = g.get('favorites', 0) / max(1, g['visits'])
    sess = g.get('avg_session_min', 0.0)
    age = g.get('days_since_release', 1)
    need_day = (100000 - g['visits']) / 30.0
    drift = ctx[0]
    s14c = max(-0.3, min(0.8, s14))
    young = 1.0 if age <= 7 else 0.0
    return [
        math.log1p(last3),
        math.log1p(last7),
        s14c,
        max(-0.3, min(0.8, s7)),
        max(-0.6, min(0.6, s7 - s_first)),
        up,
        (mx_d + 1) / (last3 + 1),
        lead0 / float(n),
        fav_r,
        sess / 20.0,
        math.log1p(age),
        g['visits'] / 25000.0,
        math.log((last3 + 1) / need_day),
        s14c * fav_r * 10,
        s14c * sess / 20.0,
        young,
        young * math.log1p(last3) / 7.0,
        drift * 20,
        drift * 20 * s14c,
        ctx[2] - 1.0,
    ]


def ranknorm(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    for rank, i in enumerate(order):
        out[i] = rank / max(1, len(vals) - 1)
    return out


def predict(games):
    ctx = week_ctx(games)
    drift = ctx[0]
    if drift < -0.016:
        return []
    elig = [g for g in games if g['visits'] < 25000]
    if not elig:
        return []
    lp = []
    rz = []
    for g in elig:
        x = feats(g, ctx)
        xn = [(x[d] - MU[d]) / SD[d] for d in range(len(x))]
        z = LOGIT_B + sum(w * v for w, v in zip(LOGIT_W, xn))
        lp.append(1 / (1 + math.exp(-max(-30.0, min(30.0, z)))))
        pred = RIDGE_YM + sum(w * v for w, v in zip(RIDGE_W, xn))
        rz.append((pred - math.log(100000 - g['visits'])) / RIDGE_SIGMA)
    ln_ = ranknorm(lp)
    rn = ranknorm(rz)
    ens = [0.5 * a + 0.5 * b for a, b in zip(ln_, rn)]
    order = sorted(range(len(elig)), key=lambda i: -ens[i])
    if drift < -0.002:
        kmax = 4
    elif drift < 0.015:
        kmax = 7
    else:
        kmax = 10
    # trim the tail: a pick whose ensemble score falls far below the
    # top pick's is likelier to dilute the score than to add to it
    top = ens[order[0]]
    picks = []
    for i in order[:kmax]:
        if picks and ens[i] < top - 0.30:
            break
        picks.append(elig[i]['id'])
    return picks


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name), encoding='utf-8') as fh:
            snap = json.load(fh)
        picks = predict(snap['games'])
        out_path = os.path.join(out_dir, name[:-3] + '.out')
        with open(out_path, 'w', encoding='utf-8') as fh:
            json.dump({'ranked': picks}, fh)
            fh.write('\n')


if __name__ == '__main__':
    main()
