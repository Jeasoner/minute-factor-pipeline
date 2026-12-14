# 库存体检: 全部factor*.feather的日期覆盖率/相对行密度, 缺文件与需检查清单
import os, sys, time, shutil
from datetime import datetime
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"): os.environ[v] = "2"
import warnings, numpy as np, pandas as pd, polars as pl
import pyarrow as pa; pa.set_cpu_count(4)
warnings.filterwarnings('ignore')
FACTOR_STORE = './factor_store_batch'
DAILY_DATA_PATH = f"{FACTOR_STORE}/" + sorted(f for f in os.listdir(FACTOR_STORE) if f.startswith('daily_pool'))[-1]
df = pd.read_feather(DAILY_DATA_PATH)
print(f"{os.path.basename(DAILY_DATA_PATH)}: {len(df)} rows")
print(df.head(5).to_string())
print(df.tail(5).to_string())
print(df['trade_date'].max())
import glob, re
POOL = df['ts_code'].nunique()
_recs = []
for _fp in sorted(glob.glob(f'{FACTOR_STORE}/factor*.feather')):
    _d = pl.read_ipc(_fp, columns=['trade_date'])
    _recs.append((int(re.findall(r'\d+', _fp.split('/')[-1])[0]), _d.height, _d['trade_date'].n_unique()))
_r = pd.DataFrame(_recs, columns=['n', 'rows', 'days']).sort_values('n')
_base = _r['days'].max()
_r['day_cov'] = _r['days'] / _base                                # 日期覆盖率
_r['density'] = _r['rows'] / (_r['days'] * POOL)                  # 原始行密度
_r['d_rel'] = _r['density'] / _r['density'].median()              # 相对群体中位数(消系统低基数)
_bad = _r[(_r['day_cov'] < 0.9) | (_r['d_rel'] < 0.85)]
_miss = sorted(set(range(1, 101)) - set(_r['n']))
print(f"体检{len(_r)}/100个 | 基准天数{_base} | 缺文件: {_miss or '无'}")
# 注：部分内容可能由AI生成
