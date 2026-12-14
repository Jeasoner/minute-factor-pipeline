# -*- coding: utf-8 -*-
# 造全套假数据: 1交易日×50票×241分钟宽表+日频快照+因子长表, 供5个脚本脱敏运行验证
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
import sys as _sys
ROOT = _sys.argv[1] if len(_sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
DAY = '20260105'
M, N = 241, 50
cols = [f'ts{i:04d}.SZ' for i in range(N)]
os.makedirs(f'{ROOT}/data/bar1min', exist_ok=True)
os.makedirs(f'{ROOT}/factor_store_batch', exist_ok=True)

dt = pd.date_range('2026-01-05 09:30', periods=M, freq='1min')

def wide(arr, dtypes=None):
    d = pd.DataFrame(arr, columns=cols)
    d.insert(0, 'datetime', dt)
    return d

# 价格随机游走
r = rng.normal(0, 0.0015, (M, N))
px = 10.0 * np.exp(np.cumsum(r, axis=0))
op0 = px[0] * (1 + rng.normal(0, 0.002, N))
hp_run = np.maximum.accumulate(px, axis=0) * (1 + np.abs(rng.normal(0, 0.002, (M, N))))
lp_run = np.minimum.accumulate(px, axis=0) * (1 - np.abs(rng.normal(0, 0.002, (M, N))))
preclose = op0 * (1 + rng.normal(0, 0.01, N))
vol_cum = np.cumsum(rng.integers(50, 5000, (M, N)).astype(float), axis=0)
amt_cum = vol_cum * px * 100
ntr_cum = np.cumsum(rng.integers(1, 60, (M, N)).astype(float), axis=0)

dirs = {
    'totalvolumetrade': vol_cum, 'totalvaluetrade': amt_cum, 'numtrades': ntr_cum,
    'lastpx': px, 'openpx': np.repeat(op0[None, :], M, axis=0),
    'highpx': hp_run, 'lowpx': lp_run, 'preclosepx': np.repeat(preclose[None, :], M, axis=0),
}
# 10档盘口
bidq, offerq, bidpx, offerpx = [], [], [], []
b1 = px * (1 - 0.001)
o1 = px * (1 + 0.001)
for k in range(10):
    tick = 0.001 + 0.002 * k
    bp = np.maximum(b1 - tick * rng.uniform(0.5, 1.5, (M, N)), 0.1)
    op_ = o1 + tick * rng.uniform(0.5, 1.5, (M, N))
    bidpx.append(bp); offerpx.append(op_)
    bidq.append(rng.integers(100, 9000, (M, N)).astype(float))
    offerq.append(rng.integers(100, 9000, (M, N)).astype(float))
    dirs[f'bidprice{k}'] = bp; dirs[f'offerprice{k}'] = op_
    dirs[f'bidorderqty{k}'] = bidq[-1]; dirs[f'offerorderqty{k}'] = offerq[-1]
dirs['bidnumorders0'] = rng.integers(1, 200, (M, N)).astype(float)
dirs['offernumorders0'] = rng.integers(1, 200, (M, N)).astype(float)
dirs['totalbidqty'] = np.sum(bidq, axis=0)
dirs['totalofferqty'] = np.sum(offerq, axis=0)
dirs['weightedavgbidpx'] = np.average(np.stack(bidpx), weights=np.stack(bidq), axis=0)
dirs['weightedavgofferpx'] = np.average(np.stack(offerpx), weights=np.stack(offerq), axis=0)
dirs['midprice'] = (b1 + o1) / 2

for k, v in dirs.items():
    os.makedirs(f'{ROOT}/data/bar1min/{k}', exist_ok=True)
    wide(v).to_feather(f'{ROOT}/data/bar1min/{k}/{DAY}.feather')

# 逐笔委托(object串)
for side, base in [('orderqty_b0', bidq[0]), ('orderqty_s0', offerq[0])]:
    os.makedirs(f'{ROOT}/data/bar1min/{side}', exist_ok=True)
    obj = np.empty((M, N), dtype=object)
    for i in range(M):
        for j in range(N):
            n = rng.integers(1, 6)
            obj[i, j] = '|'.join(f'{x:.1f}' for x in rng.uniform(50, 900, n))
    d = pd.DataFrame(obj, columns=cols)
    d.insert(0, 'datetime', dt)
    d.to_feather(f'{ROOT}/data/bar1min/{side}/{DAY}.feather')

# 日频快照 19列, 40个交易日×50票
D = 40
dates = pd.bdate_range('2025-11-10', periods=D).strftime('%Y%m%d').astype(int)
cp = 10.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (D, N)), axis=0))
op = cp * (1 + rng.normal(0, 0.01, (D, N)))
hp = np.maximum(cp, op) * (1 + np.abs(rng.normal(0, 0.01, (D, N))))
lp = np.minimum(cp, op) * (1 - np.abs(rng.normal(0, 0.01, (D, N))))
snap = pd.DataFrame({
    'trade_date': np.repeat(dates, N), 'ts_code': np.tile(cols, D),
    'ret1': (cp[1:] / cp[:-1] - 1).ravel().tolist() + [0.0] * N,
    'amount': np.abs(rng.normal(5e7, 2e7, (D, N))).ravel(),
    'volume': np.abs(rng.normal(5e6, 2e6, (D, N))).ravel(),
    'const': 1.0, 'active': True,
    'op': op.ravel(), 'hp': hp.ravel(), 'lp': lp.ravel(),
    'dvd_multi': 1.0, 'close_adj': cp.ravel() * 1.05,
    'ret': (cp[1:] / cp[:-1] - 1).ravel().tolist() + [0.0] * N,
    'ret_raw': (cp[1:] / cp[:-1] - 1).ravel().tolist() + [0.0] * N,
    'ret_cmp': (cp[1:] / cp[:-1] - 1).ravel().tolist() + [0.0] * N,
    'beta': rng.normal(1.0, 0.3, (D, N)).ravel(),
    'turn': np.abs(rng.normal(2.0, 1.0, (D, N))).ravel(),
    'tcap': np.abs(rng.normal(5e9, 2e9, (D, N))).ravel(),
    'mcap': np.abs(rng.normal(4e9, 1.5e9, (D, N))).ravel(),
})
snap.to_feather(f'{ROOT}/data/daily_pool_99999999.feather')
snap.to_feather(f'{ROOT}/factor_store_batch/daily_pool_{DAY}.feather')

# 因子长表: factor88(回测)/factor70(check)/factor901(sift遍历) — 40天×50票
for fn in [88, 70, 901]:
    vals = rng.normal(0, 1, (D, N))
    f = pd.DataFrame({'trade_date': pd.to_datetime(np.repeat(dates, N), format='%Y%m%d'),
                      'ts_code': np.tile(cols, D), f'factor{fn}': vals.ravel()})
    f.to_feather(f'{ROOT}/factor_store_batch/factor{fn}.feather')

print('假数据就绪')
print('\n'.join(sorted(os.listdir(f'{ROOT}/data/bar1min'))[:8]), f'... 共{len(os.listdir(f"{ROOT}/data/bar1min"))}目录')
print('factor_store:', sorted(os.listdir(f'{ROOT}/factor_store_batch')))
