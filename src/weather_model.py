# %% [markdown]
# # Kalshi daily high-temperature markets: forecast-error model
#
# **Idea.** Kalshi lists one market per city per day: "What will the maximum temperature at station X be on day D?",
# split into 6 brackets (two open tails plus four 2°F bins). It settles on the NWS Daily Climate Report (CLI).
#
# We turn the National Blend of Models (NBM) station forecast into a full probability distribution:
#
# 1. **Forecast** F = NBM max-temperature forecast for the settlement station, from the run available at decision time.
# 2. **Bias / scale correction** μ = a + b·F, fitted per city on past days (OLS).
# 3. **Error distribution** of T − μ, estimated from past residuals: either Normal(0, σ_city), Normal with σ depending
#    on NBM's own spread (XND), or a smoothed empirical (kernel) distribution.
# 4. **Bracket probability** P(lo ≤ T ≤ hi) = F_err(hi + 0.5 − μ) − F_err(lo − 0.5 − μ), since CLI reports whole °F.
#
# **Validation** is an expanding-window backtest: every month is predicted only with data from before that month.
# We compare Brier scores and calibration with the Kalshi price at the same moment, and simulate a betting rule.
#
# **Two decision times ("horizons")**
# * `eve`  – evening before: NBM 18/19Z run of day D−1, Kalshi price at 23:00 UTC on D−1 (6pm ET).
# * `morn` – morning of: NBM 06/07Z run of day D, Kalshi price at 13:00 UTC on D (8am ET).
#
# Data sources (all public, no account needed): Iowa Environmental Mesonet (CLI reports and NBM text-product archive),
# Kalshi public trade API (settled markets, hourly candlesticks, live quotes).
#
# Run all cells top to bottom. The first run downloads ~2 years of data (about 15–25 minutes because the Mesonet
# rate-limits requests); everything is cached, so later runs take seconds. Set `USE_DRIVE = True` to keep the cache
# in Google Drive between Colab sessions.

# %%
# ---- Setup -------------------------------------------------------------------------------------------------------
import os, io, json, time, hashlib, math, datetime as dt
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
import matplotlib.pyplot as plt

USE_DRIVE = False          # True: cache in Google Drive (survives Colab restarts)
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    CACHE_DIR = '/content/drive/MyDrive/kalshi_weather_cache'
else:
    CACHE_DIR = './kalshi_weather_cache'
os.makedirs(CACHE_DIR, exist_ok=True)

# Settlement stations, taken from each series' rules page ("maximum temperature recorded at ... (CLIxxx)").
CITIES = {
    'NYC': dict(series='KXHIGHNY',   station='KNYC'),   # Central Park
    'CHI': dict(series='KXHIGHCHI',  station='KMDW'),   # Chicago Midway
    'MIA': dict(series='KXHIGHMIA',  station='KMIA'),
    'AUS': dict(series='KXHIGHAUS',  station='KAUS'),   # Austin Bergstrom
    'LAX': dict(series='KXHIGHLAX',  station='KLAX'),
    'DEN': dict(series='KXHIGHDEN',  station='KDEN'),
    'PHL': dict(series='KXHIGHPHIL', station='KPHL'),
    'HOU': dict(series='KXHIGHTHOU', station='KHOU'),   # Houston Hobby
}

HIST_START = dt.date(2025, 1, 1)                     # first target day for forecasts / observations
TODAY = dt.datetime.now(dt.timezone.utc).date()
# Fixed end dates so that a rerun reproduces the numbers in the report. Set HIST_END = TODAY - 1 day for fresh data.
HIST_END = dt.date(2026, 12, 18)
MARKET_START = dt.date(2025, 12, 1)                  # first day for which we download Kalshi markets
MARKET_END = dt.date(2026, 12, 17)                   # last settled event used in the report
# Price history used in the report: winter 2025/26, and 11 Oct - 17 Dec 2026 (when Kalshi still served
# event-level candlesticks). Older markets are archived; their prices come from the per-market historical endpoint.
PRICE_WINDOWS = [(dt.date(2025, 12, 1), dt.date(2026, 2, 28)), (dt.date(2026, 10, 11), dt.date(2026, 12, 17))]

def in_price_windows(d):
    return any(a <= d <= b for a, b in PRICE_WINDOWS)
BACKTEST_START = dt.date(2025, 12, 1)                # first month predicted out-of-sample (needs >= ~6 months before)

KALSHI = 'https://api.elections.kalshi.com/trade-api/v2'
IEM = 'https://mesonet.agron.iastate.edu'

HORIZONS = {
    # name: (NBM run hours, run day offset vs target day, market snapshot = target day + offset (UTC))
    'eve':  dict(run_hours=(18, 19), run_day=-1, snap=pd.Timedelta(hours=-1)),   # D-1 23:00Z
    'morn': dict(run_hours=(6, 7),   run_day=0,  snap=pd.Timedelta(hours=13)),   # D   13:00Z
}

# %%
# ---- HTTP with on-disk cache, polite rate limiting and retries -----------------------------------------------------
SESSION = requests.Session()
SESSION.headers['User-Agent'] = 'columbia-course-forecasting-project'
_last_call = {}
MIN_GAP = {'mesonet.agron.iastate.edu': 2.0, 'api.elections.kalshi.com': 0.12}

def _cache_path(url):
    return os.path.join(CACHE_DIR, hashlib.md5(url.encode()).hexdigest())

def http_get(url, cache=True, max_tries=8):
    """GET url -> text. Cached on disk forever when cache=True (use only for data that can no longer change)."""
    p = _cache_path(url)
    if cache and os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            return f.read()
    host = url.split('/')[2]
    wait = 5.0
    for attempt in range(max_tries):
        gap = MIN_GAP.get(host, 0.2) - (time.time() - _last_call.get(host, 0))
        if gap > 0:
            time.sleep(gap)
        _last_call[host] = time.time()
        try:
            r = SESSION.get(url, timeout=60)
        except requests.RequestException as e:
            print('  network error, retrying:', e); time.sleep(wait); wait *= 2; continue
        if r.status_code == 200:
            if cache:
                with open(p, 'w', encoding='utf-8') as f:
                    f.write(r.text)
            return r.text
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(wait); wait = min(wait * 2, 120); continue
        raise RuntimeError(f'HTTP {r.status_code} for {url}: {r.text[:200]}')
    raise RuntimeError(f'Gave up on {url}')

def http_json(url, cache=True):
    return json.loads(http_get(url, cache=cache))

# %% [markdown]
# ## 1. Data
# ### 1a. Observed daily maximum (NWS CLI reports, via Iowa Environmental Mesonet)

# %%
def parse_cli(text):
    js = json.loads(text)
    df = pd.DataFrame(js.get('results', []))
    if df.empty:
        return pd.DataFrame(columns=['date', 'cli_high'])
    df['date'] = pd.to_datetime(df['valid']).dt.date
    df['cli_high'] = pd.to_numeric(df['high'], errors='coerce')        # 'M' (missing) -> NaN
    return df[['date', 'cli_high']]

def fetch_cli(station, years):
    out = []
    for y in years:
        url = f'{IEM}/json/cli.py?station={station}&year={y}'
        # the current year keeps changing -> do not cache it permanently
        out.append(parse_cli(http_get(url, cache=(y < TODAY.year))))
    return pd.concat(out, ignore_index=True)

# %% [markdown]
# ### 1b. NBM station forecasts (NBS text product archive)
# In the NBS product the daytime maximum for local day D is the `txn` value at forecast time D+1 00:00 UTC, and
# `xnd` is NBM's own spread (standard deviation) for that maximum.

# %%
def parse_nbs(text):
    df = pd.read_csv(io.StringIO(text))
    if df.empty or 'txn' not in df.columns:
        return pd.DataFrame(columns=['runtime', 'ftime', 'txn', 'xnd'])
    df = df[['runtime', 'ftime', 'txn', 'xnd']].dropna(subset=['txn'])
    df['runtime'] = pd.to_datetime(df['runtime'])
    df['ftime'] = pd.to_datetime(df['ftime'])
    return df

def fetch_nbs(station, start, end, months_per_call=2):
    """All NBS runs with runtime in [start, end). Large ranges are split into chunks."""
    out, cur = [], pd.Timestamp(start)
    end = pd.Timestamp(end)
    while cur < end:
        nxt = min(cur + pd.DateOffset(months=months_per_call), end)
        url = (f'{IEM}/cgi-bin/request/mos.py?station={station}&model=NBS'
               f'&sts={cur:%Y-%m-%dT%H:%M}Z&ets={nxt:%Y-%m-%dT%H:%M}Z&format=csv')
        complete = nxt.date() < TODAY            # past chunks never change -> cache
        out.append(parse_nbs(http_get(url, cache=complete)))
        cur = nxt
    return pd.concat(out, ignore_index=True)

def nbs_features(nbs):
    """One row per target date with the max-temp forecast of each horizon's run."""
    nbs = nbs.copy()
    nbs['runtime'] = pd.to_datetime(nbs['runtime']); nbs['ftime'] = pd.to_datetime(nbs['ftime'])
    if nbs.empty:
        return pd.DataFrame(columns=['date'] + [f'{k}_{h}' for h in HORIZONS for k in ('nbm', 'xnd')])
    mx = nbs[nbs['ftime'].dt.hour == 0].copy()                 # 00Z rows carry the daytime maximum
    mx['date'] = (mx['ftime'] - pd.Timedelta(days=1)).dt.date
    mx['run_day'] = (pd.to_datetime(mx['runtime'].dt.date) - pd.to_datetime(mx['date'])).dt.days
    mx['run_hour'] = mx['runtime'].dt.hour
    rows = []
    for h, cfg in HORIZONS.items():
        sel = mx[(mx['run_day'] == cfg['run_day']) & (mx['run_hour'].isin(cfg['run_hours']))]
        sel = sel.sort_values('runtime').groupby('date').last()      # latest qualifying run
        rows.append(sel[['txn', 'xnd']].rename(columns={'txn': f'nbm_{h}', 'xnd': f'xnd_{h}'}))
    return pd.concat(rows, axis=1).reset_index()

# %% [markdown]
# ### 1c. Kalshi: settled markets, settlement values and historical prices

# %%
def event_date(event_ticker):
    """'KXHIGHNY-26DEC17' -> date(2026,12,17)"""
    return dt.datetime.strptime(event_ticker.split('-')[-1], '%y%b%d').date()

def bracket_bounds(m):
    """Continuous temperature interval [lo, hi) that makes the market resolve YES (CLI reports whole degrees)."""
    st = m['strike_type']
    if st == 'less':        # "43° or below": T < cap
        return -np.inf, m['cap_strike'] - 0.5
    if st == 'greater':     # "52° or above": T > floor
        return m['floor_strike'] + 0.5, np.inf
    if st == 'between':     # "44° to 45°"
        return m['floor_strike'] - 0.5, m['cap_strike'] + 0.5
    raise ValueError(st)

def markets_frame(events):
    rows = []
    for e in events:
        d = event_date(e['event_ticker'])
        for m in e.get('markets', []):
            lo, hi = bracket_bounds(m)
            rows.append(dict(event=e['event_ticker'], date=d, ticker=m['ticker'], label=m.get('yes_sub_title', ''),
                             lo=lo, hi=hi, result=m.get('result', ''),
                             settle_value=pd.to_numeric(m.get('expiration_value'), errors='coerce')))
    return pd.DataFrame(rows)

def fetch_settled_events(series, min_date):
    """Settled events (newest first) back to min_date."""
    events, cursor = [], ''
    while True:
        url = f'{KALSHI}/events?series_ticker={series}&status=settled&with_nested_markets=true&limit=200'
        if cursor:
            url += f'&cursor={cursor}'
        js = http_json(url, cache=False)
        batch = js.get('events', [])
        events += batch
        cursor = js.get('cursor', '')
        if not batch or not cursor or event_date(batch[-1]['event_ticker']) < min_date:
            break
    events = [e for e in events if min_date <= event_date(e['event_ticker']) <= MARKET_END]
    # Kalshi archives older markets: their events come back without nested markets -> use the historical endpoint
    if any(not e.get('markets') for e in events):
        by = {}
        for m in fetch_historical_markets(series, min_date):
            by.setdefault(m['event_ticker'], []).append(m)
        for e in events:
            if not e.get('markets'):
                e['markets'] = by.get(e['event_ticker'], [])
    return events

def fetch_historical_markets(series, min_date):
    out, cursor = [], ''
    while True:
        url = f'{KALSHI}/historical/markets?series_ticker={series}&limit=1000'
        if cursor:
            url += f'&cursor={cursor}'
        js = http_json(url, cache=False)
        batch = js.get('markets', [])
        out += batch
        cursor = js.get('cursor', '')
        if not batch or not cursor or event_date(batch[-1]['event_ticker']) < min_date:
            break
    return out


def _snap(candles, ts, key):
    prior = [c for c in candles if c['end_period_ts'] <= ts]
    if not prior:
        return np.nan, np.nan
    c = prior[-1]
    def g(side):
        v = (c.get(side) or {}).get(key)
        return float(v) if v not in (None, '') else np.nan
    return g('yes_bid'), g('yes_ask')

def fetch_snapshots(series, event, d, tickers=()):
    """Best bid / ask of every bracket at each horizon's snapshot time (last hourly candle at or before it)."""
    D = pd.Timestamp(d).tz_localize('UTC')
    start, end = D - pd.Timedelta(hours=9), D + pd.Timedelta(hours=14)
    url = (f'{KALSHI}/series/{series}/events/{event}/candlesticks?start_ts={int(start.timestamp())}'
           f'&end_ts={int(end.timestamp())}&period_interval=60')
    js = http_json(url, cache=True)          # settled event -> history is final
    pairs = [(tk, cs, 'close_dollars') for tk, cs in zip(js.get('market_tickers', []), js.get('market_candlesticks', []))]
    if not pairs:
        for tk in tickers:
            u = (f'{KALSHI}/historical/markets/{tk}/candlesticks?start_ts={int(start.timestamp())}'
                 f'&end_ts={int(end.timestamp())}&period_interval=60')
            pairs.append((tk, http_json(u, cache=True).get('candlesticks', []), 'close'))
    rows = []
    for tk, candles, key in pairs:
        for h, cfg in HORIZONS.items():
            bid, ask = _snap(candles, (D + cfg['snap']).timestamp(), key)
            rows.append(dict(ticker=tk, horizon=h, bid=bid, ask=ask))
    return rows

# %% [markdown]
# ### 1d. Download everything (cached)

# %%
def build_history(cities=CITIES):
    obs, fc, mkts, snaps = [], [], [], []
    years = range(HIST_START.year, TODAY.year + 1)
    for c, cfg in cities.items():
        print(f'[{c}] CLI ...', end=' ')
        o = fetch_cli(cfg['station'], years); o['city'] = c; obs.append(o)
        print('NBM ...', end=' ')
        nb = fetch_nbs(cfg['station'], HIST_START - dt.timedelta(days=2), TODAY + dt.timedelta(days=1))
        f = nbs_features(nb); f['city'] = c; fc.append(f)
        print('Kalshi markets ...', end=' ')
        ev = fetch_settled_events(cfg['series'], MARKET_START)
        m = markets_frame(ev); m['city'] = c; mkts.append(m)
        print(f'prices for {len(ev)} events ...', end=' ')
        for e in ev:
            if not in_price_windows(event_date(e['event_ticker'])):
                continue
            for r in fetch_snapshots(cfg['series'], e['event_ticker'], event_date(e['event_ticker']),
                                     [m['ticker'] for m in e['markets']]):
                r['city'] = c; snaps.append(r)
        print('done')
    obs = pd.concat(obs, ignore_index=True)
    fc = pd.concat(fc, ignore_index=True)
    mkts = pd.concat(mkts, ignore_index=True)
    snaps = pd.DataFrame(snaps)
    return obs, fc, mkts, snaps

if __name__ == '__main__' and os.environ.get('WX_OFFLINE') != '1':
    obs, fc, mkts, snaps = build_history()
    print(obs.shape, fc.shape, mkts.shape, snaps.shape)

# %% [markdown]
# ### 1e. Cleaning: one row per (city, day)
# The truth is Kalshi's own settlement value when the market exists; otherwise the CLI value. We report how often the two
# disagree (CLI reports can be corrected after publication), and drop days with a missing forecast or truth.

# %%
def build_daily(obs, fc, mkts):
    settle = mkts.groupby(['city', 'date'])['settle_value'].first().reset_index()
    d = obs.merge(fc, on=['city', 'date'], how='outer').merge(settle, on=['city', 'date'], how='left')
    both = d.dropna(subset=['cli_high', 'settle_value'])
    mism = (both['cli_high'] != both['settle_value'])
    print(f'CLI vs Kalshi settlement: {len(both)} days compared, {mism.sum()} disagree '
          f'({mism.mean():.1%}); Kalshi value is used as truth.')
    d['truth'] = d['settle_value'].fillna(d['cli_high'])
    d = d[(d['date'] >= HIST_START) & (d['date'] <= HIST_END)]
    for h in HORIZONS:
        n_missing = d[f'nbm_{h}'].isna().sum()
        print(f'  {h}: {n_missing} of {len(d)} city-days have no NBM forecast and are dropped for that horizon')
    d = d.dropna(subset=['truth']).sort_values(['city', 'date']).reset_index(drop=True)
    d['month'] = pd.to_datetime(d['date']).dt.to_period('M')
    return d

if __name__ == '__main__' and os.environ.get('WX_OFFLINE') != '1':
    daily = build_daily(obs, fc, mkts)
    display(daily.groupby('city').agg(days=('truth', 'size'), first=('date', 'min'), last=('date', 'max'),
                                      mean_high=('truth', 'mean')))

# %% [markdown]
# ## 2. Model
# For each city: μ = a + b·F by OLS. The error distribution of T − μ has three candidate forms; we pick by out-of-sample
# Brier score in the backtest (model selection). Probabilities are clipped to [0.5%, 99.5%] — no weather model should be
# certain a day ahead.

# %%
VARIANTS = ['normal', 'normal_xnd', 'kernel']

class ErrorModel:
    def __init__(self, variant='kernel', min_days=60):
        self.variant, self.min_days, self.params = variant, min_days, {}

    def fit(self, df, h):
        f, x = f'nbm_{h}', f'xnd_{h}'
        d = df.dropna(subset=[f, 'truth'])
        pooled_resid = []
        for c, g in d.groupby('city'):
            if len(g) < self.min_days:
                continue
            b, a = np.polyfit(g[f], g['truth'], 1)
            r = g['truth'] - (a + b * g[f])
            p = dict(a=a, b=b, sigma=r.std(ddof=2), resid=r.values, n=len(g))
            # sigma^2 = c0 + c1 * xnd^2  (fit on squared residuals, kept positive)
            xx = g[x].fillna(g[x].median()).values ** 2
            if np.ptp(xx) > 0:
                c1, c0 = np.polyfit(xx, r.values ** 2, 1)
                c1 = max(c1, 0.0); c0 = max(c0, 0.25)
            else:
                c1, c0 = 0.0, r.var()
            p.update(c0=c0, c1=c1, xnd_med=np.nanmedian(g[x]))
            p['bw'] = 1.06 * p['sigma'] * len(r) ** -0.2      # Silverman bandwidth for the kernel variant
            self.params[c] = p
        self.h = h
        return self

    def cdf(self, city, F, xnd, t):
        """P(T < t) for arrays F, xnd, t (same length)."""
        p = self.params[city]
        mu = p['a'] + p['b'] * np.asarray(F, float)
        t = np.asarray(t, float)
        if self.variant == 'normal':
            return norm.cdf((t - mu) / p['sigma'])
        if self.variant == 'normal_xnd':
            xv = np.where(np.isnan(np.asarray(xnd, float)), p['xnd_med'], xnd)
            s = np.sqrt(p['c0'] + p['c1'] * xv ** 2)
            return norm.cdf((t - mu) / s)
        if self.variant == 'kernel':
            z = (t[:, None] - mu[:, None] - p['resid'][None, :]) / p['bw']
            return norm.cdf(z).mean(axis=1)
        raise ValueError(self.variant)

    def prob(self, city, F, xnd, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        up = np.where(np.isinf(hi), 1.0, self.cdf(city, F, xnd, np.where(np.isinf(hi), 0, hi)))
        dn = np.where(np.isinf(lo), 0.0, self.cdf(city, F, xnd, np.where(np.isinf(lo), 0, lo)))
        return np.clip(up - dn, 0.005, 0.995)

# %% [markdown]
# ## 3. Backtest (expanding window, month by month)
# Each Kalshi bracket on each past day becomes one binary forecast. For month M we fit on all days before M only.
# The market forecast is the bid/ask midpoint at the same moment, normalised so the 6 brackets sum to 1.

# %%
def bracket_table(daily, mkts, snaps):
    t = mkts.merge(daily[['city', 'date', 'truth'] + [f'{k}_{h}' for k in ('nbm', 'xnd') for h in HORIZONS]],
                   on=['city', 'date'], how='inner')
    t['y'] = ((t['truth'] >= t['lo']) & (t['truth'] < t['hi'])).astype(int)
    chk = t.groupby('event')['y'].sum()
    bad = chk[chk != 1]
    if len(bad):
        print(f'warning: {len(bad)} events where the truth does not fall in exactly one bracket (dropped)')
        t = t[~t['event'].isin(bad.index)]
    # consistency with Kalshi's own result field
    agree = (t['y'] == (t['result'] == 'yes').astype(int)).mean()
    print(f'bracket outcomes agree with Kalshi "result" field: {agree:.2%}')
    s = snaps.pivot_table(index='ticker', columns='horizon', values=['bid', 'ask'])
    s.columns = [f'{a}_{b}' for a, b in s.columns]
    t = t.merge(s, left_on='ticker', right_index=True, how='left')
    for h in HORIZONS:
        mid = (t[f'bid_{h}'] + t[f'ask_{h}']) / 2
        t[f'mkt_{h}'] = mid / mid.groupby(t['event']).transform('sum')
    t['month'] = pd.to_datetime(t['date']).dt.to_period('M')
    return t

def backtest(daily, br, h, variants=VARIANTS, start=BACKTEST_START):
    out = []
    months = sorted(br.loc[pd.to_datetime(br['date']) >= pd.Timestamp(start), 'month'].unique())
    for M in months:
        train = daily[daily['month'] < M]
        test = br[(br['month'] == M)].dropna(subset=[f'nbm_{h}'])
        if test.empty:
            continue
        for v in variants:
            mdl = ErrorModel(v).fit(train, h)
            for c, g in test.groupby('city'):
                if c not in mdl.params:
                    continue
                q = mdl.prob(c, g[f'nbm_{h}'], g[f'xnd_{h}'], g['lo'], g['hi'])
                out.append(pd.DataFrame({'idx': g.index, 'variant': v, 'q': q}))
    res = pd.concat(out).pivot(index='idx', columns='variant', values='q')
    res.columns = [f'q_{v}' for v in res.columns]
    return br.join(res, how='inner')

def brier(p, y):
    return np.mean((np.asarray(p) - np.asarray(y)) ** 2)

def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3); y = np.asarray(y)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def score_table(bt, h, by=None):
    d = bt.dropna(subset=[f'mkt_{h}'])
    cols = [c for c in d.columns if c.startswith('q_')] + [f'mkt_{h}']
    def one(g):
        r = {'brackets': len(g), 'events': g['event'].nunique()}
        for c in cols:
            r[f'Brier {c}'] = brier(g[c], g['y'])
        for c in cols:
            r[f'LogLoss {c}'] = logloss(g[c], g['y'])
        return pd.Series(r)
    if by is None:
        return one(d).to_frame('all').T
    return d.groupby(by).apply(one)

if __name__ == '__main__' and os.environ.get('WX_OFFLINE') != '1':
    br = bracket_table(daily, mkts, snaps)
    BT = {h: backtest(daily, br, h) for h in HORIZONS}
    for h in HORIZONS:
        print(f'\n=== horizon: {h} (only brackets that have a market price) ===')
        display(score_table(BT[h], h).round(4))
        display(score_table(BT[h], h, by='city').round(4))

# %% [markdown]
# ### Calibration and error distribution

# %%
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#666666'

def calibration_plot(bt, h, variant, ax=None, bins=np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0])):
    d = bt.dropna(subset=[f'mkt_{h}'])
    ax = ax or plt.gca()
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls='--')
    for col, lab, colr in [(f'q_{variant}', f'model ({variant})', BLUE), (f'mkt_{h}', 'Kalshi price', ORANGE)]:
        b = pd.cut(d[col], bins, include_lowest=True)
        g = d.groupby(b, observed=True).agg(p=(col, 'mean'), f=('y', 'mean'), n=('y', 'size'))
        ax.plot(g['p'], g['f'], marker='o', ms=5, lw=2, color=colr, label=lab)
    ax.set_xlabel('forecast probability'); ax.set_ylabel('observed frequency')
    ax.set_title(f'Calibration, horizon = {h}')
    ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False)

def residual_plot(daily, h, ax=None):
    ax = ax or plt.gca()
    d = daily.dropna(subset=[f'nbm_{h}'])
    r = d['truth'] - d[f'nbm_{h}']
    ax.hist(r, bins=np.arange(-12.5, 13, 1), color=BLUE, edgecolor='white', linewidth=1)
    ax.set_xlabel('observed max − NBM forecast (°F)'); ax.set_ylabel('city-days')
    ax.set_title(f'Raw NBM error, {h}: mean {r.mean():+.2f}, sd {r.std():.2f}')
    ax.spines[['top', 'right']].set_visible(False)

if __name__ == '__main__' and os.environ.get('WX_OFFLINE') != '1':
    best = {h: min(VARIANTS, key=lambda v: brier(BT[h].dropna(subset=[f'mkt_{h}'])[f'q_{v}'],
                                                 BT[h].dropna(subset=[f'mkt_{h}'])['y'])) for h in HORIZONS}
    print('best variant by out-of-sample Brier:', best)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for i, h in enumerate(HORIZONS):
        residual_plot(daily, h, axes[0, i])
        calibration_plot(BT[h], h, best[h], axes[1, i])
    plt.tight_layout(); plt.savefig('validation.png', dpi=150); plt.show()

# %% [markdown]
# ## 4. From probabilities to bets — simulated on the backtest
# Rule: for every bracket compare the model with the price you would actually pay.
# Buying YES costs the ask; buying NO costs 1 − bid. Bet the side whose edge (model probability − price) exceeds θ.
# P&L per $1 staked = 1/price − 1 if the side wins, −1 if not (fees ignored, as in the course rules).
# If the model has no edge over the market, this curve is negative for every θ — that is a valid finding.

# %%
def simulate(bt, h, variant, thresholds=(0.0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20), one_per_event=True,
             min_price=0.03, max_price=0.97):
    d = bt.dropna(subset=[f'bid_{h}', f'ask_{h}']).copy()
    q = d[f'q_{variant}']
    d['edge_yes'] = q - d[f'ask_{h}']
    d['edge_no'] = (1 - q) - (1 - d[f'bid_{h}'])
    d['side'] = np.where(d['edge_yes'] >= d['edge_no'], 'YES', 'NO')
    d['edge'] = d[['edge_yes', 'edge_no']].max(axis=1)
    d['price'] = np.where(d['side'] == 'YES', d[f'ask_{h}'], 1 - d[f'bid_{h}'])
    d['p_side'] = np.where(d['side'] == 'YES', q, 1 - q)
    d['win'] = np.where(d['side'] == 'YES', d['y'] == 1, d['y'] == 0)
    d = d[(d['price'] >= min_price) & (d['price'] <= max_price)]
    rows, trades = [], {}
    for th in thresholds:
        s = d[d['edge'] > th]
        if one_per_event:
            s = s.sort_values('edge', ascending=False).groupby('event').head(1)
        pnl = np.where(s['win'], 1 / s['price'] - 1, -1.0)
        exp = s['p_side'] / s['price'] - 1
        rows.append(dict(threshold=th, bets=len(s), win_rate=s['win'].mean(), avg_price=s['price'].mean(),
                         exp_pnl_per_dollar=exp.mean(), real_pnl_per_dollar=pnl.mean(),
                         se=pnl.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan,
                         brier_of_bets=brier(s['p_side'], s['win'].astype(int))))
        trades[th] = s.assign(pnl=pnl)
    return pd.DataFrame(rows), trades

if __name__ == '__main__' and os.environ.get('WX_OFFLINE') != '1':
    SIM = {}
    for h in HORIZONS:
        tab, tr = simulate(BT[h], h, best[h])
        SIM[h] = (tab, tr)
        print(f'\n=== betting rule backtest, horizon {h}, variant {best[h]} (one bet per event) ===')
        display(tab.round(3))

# %% [markdown]
# ## 5. Live: today's open markets
# Uses the newest NBM run, a model refitted on all history, and the current Kalshi order book.
# `stake` is a quarter-Kelly suggestion on a $1,000 bankroll capped at $200 (course rule); round it and apply judgment.
# Expected P&L uses the course formula s·q/p − s.

# %%
BANKROLL, KELLY_FRACTION, MAX_STAKE = 1000, 0.25, 200

def live_table(models, cities=CITIES, min_edge=0.0):
    rows = []
    now = pd.Timestamp.now(tz='UTC').tz_localize(None)
    for c, cfg in cities.items():
        evs = http_json(f'{KALSHI}/events?series_ticker={cfg["series"]}&status=open&with_nested_markets=true',
                        cache=False).get('events', [])
        nb = parse_nbs(http_get(f'{IEM}/cgi-bin/request/mos.py?station={cfg["station"]}&model=NBS'
                                f'&sts={(now - pd.Timedelta(hours=40)):%Y-%m-%dT%H:%M}Z'
                                f'&ets={(now + pd.Timedelta(hours=1)):%Y-%m-%dT%H:%M}Z&format=csv', cache=False))
        for e in evs:
            d = event_date(e['event_ticker'])
            target = pd.Timestamp(d) + pd.Timedelta(days=1)            # ftime carrying day d's maximum
            cand = nb[nb['ftime'] == target].sort_values('runtime')
            if cand.empty:
                continue
            run = cand.iloc[-1]
            h = 'morn' if run['runtime'].date() == d else 'eve'
            mdl = models[h]
            if c not in mdl.params:
                continue
            for m in e['markets']:
                lo, hi = bracket_bounds(m)
                q = float(mdl.prob(c, [run['txn']], [run['xnd']], [lo], [hi])[0])
                yb = float(m.get('yes_bid_dollars') or 'nan'); ya = float(m.get('yes_ask_dollars') or 'nan')
                for side, p_side, price in (('YES', q, ya), ('NO', 1 - q, 1 - yb)):
                    if not (0 < price < 1):
                        continue
                    edge = p_side - price
                    kelly = max(edge / (1 - price), 0)
                    stake = min(MAX_STAKE, round(BANKROLL * KELLY_FRACTION * kelly))
                    rows.append(dict(city=c, date=d, ticker=m['ticker'], bracket=m.get('yes_sub_title', ''),
                                     nbm_run=run['runtime'], nbm_max=run['txn'], nbm_sd=run['xnd'], horizon=h,
                                     side=side, q_side=round(p_side, 3), price=price, edge=round(edge, 3),
                                     stake=stake, exp_pnl=round(stake * p_side / price - stake, 2) if stake else 0.0))
    t = pd.DataFrame(rows)
    return t[t['edge'] > min_edge].sort_values('edge', ascending=False)

if __name__ == '__main__' and os.environ.get('WX_OFFLINE') != '1':
    MODELS = {h: ErrorModel(best[h]).fit(daily, h) for h in HORIZONS}
    LIVE = live_table(MODELS)
    print('Snapshot taken at', pd.Timestamp.now(tz='America/New_York'))
    display(LIVE.head(30))

# %% [markdown]
# ## 5b. The rule we actually bet: buy the favourite bracket in the morning
# The backtest shows the model does not beat the market, but one pattern held in two separate periods: the bracket
# the market rates most likely is slightly under-priced at 8 am ET (favourite–longshot bias). Our probability for such
# a bet is the ask plus the edge measured in the backtest; the stake is a fraction of Kelly, capped at $200.

# %%
def favourite_backtest(bt, h='morn'):
    b = bt.dropna(subset=[f'ask_{h}', f'mkt_{h}'])
    fav = b.sort_values(f'mkt_{h}', ascending=False).groupby('event').head(1).copy()
    fav['pnl'] = np.where(fav['y'] == 1, 1 / fav[f'ask_{h}'] - 1, -1.0)
    fav['season'] = np.where(pd.to_datetime(fav['date']).dt.month.isin([12, 1, 2]) &
                             (pd.to_datetime(fav['date']) < pd.Timestamp('2026-06-01')), 'Dec25-Feb26', 'later')
    def summ(g):
        return pd.Series(dict(bets=len(g), win_rate=g['y'].mean(), avg_ask=g[f'ask_{h}'].mean(),
                              ret_per_dollar=g['pnl'].mean(), se=g['pnl'].std(ddof=1) / np.sqrt(len(g))))
    table = pd.concat([fav.groupby('season').apply(summ), summ(fav).to_frame('all').T])
    edge = fav['y'].mean() - fav[f'ask_{h}'].mean()          # how much the favourite wins above its price
    return table, edge

def favourite_table(edge, last_event_date, cities=CITIES, kelly_fraction=0.5):
    """Today's favourite bracket in every city, with our probability q = ask + edge and a fractional-Kelly stake."""
    rows = []
    for c, cfg in cities.items():
        evs = http_json(f'{KALSHI}/events?series_ticker={cfg["series"]}&status=open&with_nested_markets=true',
                        cache=False).get('events', [])
        for e in evs:
            d = event_date(e['event_ticker'])
            if d > last_event_date:
                continue
            ms = [m for m in e['markets'] if m.get('yes_ask_dollars') and m.get('yes_bid_dollars')]
            if not ms:
                continue
            m = max(ms, key=lambda m: float(m['yes_bid_dollars']) + float(m['yes_ask_dollars']))
            ask = float(m['yes_ask_dollars'])
            if not 0.05 < ask < 0.95:          # outcome (nearly) known -> not allowed / no value
                continue
            q = min(ask + edge, 0.99)
            kelly = max((q - ask) / (1 - ask), 0)
            stake = min(MAX_STAKE, round(BANKROLL * kelly_fraction * kelly))
            rows.append(dict(city=c, date=d, ticker=m['ticker'], question=e.get('title', ''),
                             bracket=m.get('yes_sub_title', ''), side='YES', ask=ask, q=round(q, 3),
                             stake=stake, exp_pnl=round(stake * q / ask - stake, 2)))
    return pd.DataFrame(rows).sort_values(['date', 'city'])

if __name__ == '__main__' and os.environ.get('WX_OFFLINE') != '1':
    FAV, EDGE = favourite_backtest(BT['morn'], 'morn')
    display(FAV.round(3))
    print(f'edge used for q: {EDGE:+.3f}')
    # Course rule: every event must be decided by Dec 21, 11:59 pm ET -> only bet events up to Dec 20.
    display(favourite_table(EDGE, last_event_date=dt.date(2026, 12, 20)))

# %% [markdown]
# ## 6. Bet log
# Fill in each bet exactly as emailed to the CA (entry price = the price in your screenshot). After the events settle,
# set `won` to 1 or 0; the cell computes expected P&L, realised P&L, final bankroll and the Brier score.
# Bets you do not place count as $0 stake with probability 0.5 (course rule).

# %%
BETS = [
    # dict(time_sent='2026-12-19 18:05 ET', ticker='KXHIGHNY-26DEC20-B42.5', question='...', side='NO',
    #      price=0.62, stake=120, q=0.74, won=None),
]

def bet_log(bets, n_required=5, bankroll=1000):
    b = pd.DataFrame(bets, columns=['time_sent', 'ticker', 'question', 'side', 'price', 'stake', 'q', 'won'])
    if b.empty:
        print('no bets yet'); return b
    b['contracts'] = b['stake'] / b['price']
    b['exp_pnl'] = b['stake'] * b['q'] / b['price'] - b['stake']
    b['pnl'] = np.where(b['won'].isna(), np.nan, np.where(b['won'] == 1, b['contracts'] - b['stake'], -b['stake']))
    print(f"staked ${b['stake'].sum():.0f} of ${bankroll}; expected P&L ${b['exp_pnl'].sum():+.2f}")
    done = b.dropna(subset=['won'])
    if len(done):
        qs = list(done['q']) + [0.5] * (n_required - len(b))
        ys = list(done['won'].astype(int)) + [0] * (n_required - len(b))
        print(f"realised P&L ${done['pnl'].sum():+.2f}; final bankroll ${bankroll + done['pnl'].sum():.2f}; "
              f"Brier {brier(qs, ys):.4f}")
    return b

if __name__ == '__main__' and os.environ.get('WX_OFFLINE') != '1':
    display(bet_log(BETS))
