"""Offline test: real API samples for the parsers + a realistic synthetic history for model/backtest/simulation."""
import os, json, builtins
os.environ['WX_OFFLINE'] = '1'
builtins.display = lambda x: print(x.to_string() if hasattr(x, 'to_string') else x)
import numpy as np, pandas as pd, datetime as dt
import matplotlib; matplotlib.use('Agg')
import sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import weather_model as W

# ---- 1. parsers on real samples ----
nb = W.parse_nbs(open(os.path.join(os.path.dirname(__file__), 'sample', 'nbs_knyc.csv')).read())
f = W.nbs_features(nb)
print(f)
# Dec 10: eve = run 12-09 18Z -> 51 ; morn = run 12-10 06Z -> 52 ; Dec 9: eve=None (run 12-08 18Z has 12-10 00Z = Dec 9 max = 50)
r10 = f[f.date == dt.date(2026, 12, 10)].iloc[0]; r9 = f[f.date == dt.date(2026, 12, 9)].iloc[0]
assert r10.nbm_eve == 51 and r10.nbm_morn == 52 and r9.nbm_eve == 50 and r9.nbm_morn == 50, (r9, r10)
cli = W.parse_cli(json.dumps({"results": [{"station": "KNYC", "valid": "2026-12-10", "high": 50, "low": 39},
                                          {"station": "KNYC", "valid": "2026-12-11", "high": "M", "low": 42}]}))
assert cli.cli_high.isna().sum() == 1
ev = json.load(open(os.path.join(os.path.dirname(__file__), 'sample', 'events_knyc.json')))['events']
m = W.markets_frame(ev)
print(m[['ticker', 'lo', 'hi', 'result', 'settle_value']])
for e, g in m.groupby('event'):
    v = g.settle_value.iloc[0]
    hit = g[(v >= g.lo) & (v < g.hi)]
    assert len(hit) == 1 and hit.result.iloc[0] == 'yes', e
print('parsers OK')

# ---- 2. synthetic history ----
rng = np.random.default_rng(0)
days = pd.date_range('2025-01-01', '2026-12-17').date
obs, fc, mk, sn = [], [], [], []
for ci, c in enumerate(W.CITIES):
    base = 50 + 10 * ci % 30
    for d in days:
        doy = pd.Timestamp(d).dayofyear
        clim = base + 20 * np.sin(2 * np.pi * (doy - 110) / 365)
        sd = rng.choice([1.5, 2.5, 4.0])
        truth = round(clim + rng.normal(0, 6) )
        fe = truth - 0.7 + rng.normal(0, sd)              # biased, heteroscedastic forecast
        fm = truth - 0.5 + rng.normal(0, sd * 0.7)
        obs.append(dict(city=c, date=d, cli_high=truth))
        fc.append(dict(city=c, date=d, nbm_eve=round(fe), xnd_eve=round(sd / 1.5), nbm_morn=round(fm), xnd_morn=round(sd / 2)))
        if d >= W.MARKET_START:
            ev = f'{W.CITIES[c]["series"]}-{d:%y%b%d}'.upper()
            center = int(round(fe)) - 5
            edges = [center + 2 * k for k in range(5)]
            # market prob: slightly mis-scaled normal around a noisy forecast
            mu_m = fe + 0.4 + rng.normal(0, 0.8); s_m = 2.6
            bounds = [(-np.inf, edges[0] - .5)] + [(edges[k] - .5, edges[k] + 1.5) for k in range(4)] + [(edges[4] - .5, np.inf)]
            for j, (lo, hi) in enumerate(bounds):
                tk = f'{ev}-{j}'
                p = W.norm.cdf((hi - mu_m) / s_m) - W.norm.cdf((lo - mu_m) / s_m)
                mk.append(dict(event=ev, date=d, ticker=tk, label='', lo=lo, hi=hi,
                               result='yes' if lo <= truth < hi else 'no', settle_value=float(truth), city=c))
                for h in W.HORIZONS:
                    mid = np.clip(p + rng.normal(0, 0.01), 0.01, 0.99)
                    sn.append(dict(ticker=tk, horizon=h, bid=round(mid - 0.01, 2), ask=round(mid + 0.01, 2), city=c))
obs, fc, mkts, snaps = map(pd.DataFrame, (obs, fc, mk, sn))
W.HIST_END = dt.date(2026, 12, 17)
daily = W.build_daily(obs, fc, mkts)
br = W.bracket_table(daily, mkts, snaps)
BT = {h: W.backtest(daily, br, h) for h in W.HORIZONS}
best = {}
for h in W.HORIZONS:
    t = W.score_table(BT[h], h); print(t.round(4).T)
    best[h] = min(W.VARIANTS, key=lambda v: W.brier(BT[h][f'q_{v}'], BT[h]['y']))
print(best)
print(W.score_table(BT['eve'], 'eve', by='city').round(4).iloc[:, :6])
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for i, h in enumerate(W.HORIZONS):
    W.residual_plot(daily, h, axes[0, i]); W.calibration_plot(BT[h], h, best[h], axes[1, i])
plt.tight_layout(); plt.close('all')
for h in W.HORIZONS:
    tab, tr = W.simulate(BT[h], h, best[h]); print(tab.round(3))
M = {h: W.ErrorModel(best[h]).fit(daily, h) for h in W.HORIZONS}
q = M['eve'].prob('NYC', [40] * 6, [2] * 6, [-np.inf, 35.5, 37.5, 39.5, 41.5, 43.5], [35.5, 37.5, 39.5, 41.5, 43.5, np.inf])
print('probs sum', q.round(3), q.sum().round(3))
W.bet_log([dict(time_sent='x', ticker='T', question='q', side='NO', price=0.6, stake=100, q=0.7, won=1),
           dict(time_sent='x', ticker='T2', question='q', side='YES', price=0.3, stake=50, q=0.4, won=0)])
fav, edge = W.favourite_backtest(BT['morn'], 'morn'); print(fav.round(3)); print('edge', round(edge,3))
print('ALL OK')
