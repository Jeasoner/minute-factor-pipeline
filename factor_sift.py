# 因子值粗筛_全量遍历（唯一版; ROLL_WINDOW=1时跳过rolling即raw, 3/5/10=N日平滑）
# 账本=factor_roll{N}.csv 随参数独立——roll1与roll3互不混
# 用法: 顺序执行 → 账本17列; factor_sum.csv 顶栏8列 + 按ROLL分块
# ============ Cell A: 参数区(与回测脚本同口径) ============
import os, glob, datetime, re
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[v] = "2"
import warnings, numpy as np, pandas as pd, polars as pl
from scipy.stats import rankdata, ttest_1samp
from tqdm.auto import tqdm
warnings.filterwarnings('ignore')
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
FACTOR_STORE = './factor_store_batch'
DAILY_DATA_PATH = f"{FACTOR_STORE}/" + sorted(f for f in os.listdir(FACTOR_STORE) if f.startswith('daily_pool'))[-1]
RETURN_FIELD, USE_COMPOUND = 'ret1', False
HOLD_PERIOD, EXEC_LAG = 1, 1
ANNUAL_DAYS, MIN, MAX, N_GROUPS = 240, 0.01, 0.99, 10
PRINT_TH = 0.04
ROLL_WINDOW = 3   # 改 1/3/5/10 即换账本; 同ROLL重跑只补缺/过期因子
# ============ Cell B: 日频装配(同回测脚本) ============
df_pl = (
    pl.read_ipc(DAILY_DATA_PATH, columns=['trade_date', 'ts_code', RETURN_FIELD, 'active', 'hp', 'lp'])
    .filter(pl.col('active') == True)
    .with_columns(pl.col('trade_date').cast(pl.Utf8).str.to_date('%Y%m%d').alias('trade_date'))
    .filter(pl.col('hp') != pl.col('lp'))
)
df_daily = df_pl.to_pandas()
df_daily['trade_date'] = pd.to_datetime(df_daily['trade_date'])
return_panel = df_daily.pivot(index='trade_date', columns='ts_code', values=RETURN_FIELD)
fltr_wide = df_daily.pivot(index='trade_date', columns='ts_code', values='active')
print(f"日频就绪 {return_panel.shape} | 因子遍历开始...")
# ============ Cell C: 评价基元(0921原文) ============
def _rowwise_spearman(a, b):
    av, bv = a.to_numpy(), b.to_numpy()
    nv = (a.notna() & b.notna()).to_numpy()
    cnt = nv.sum(axis=1)
    off = (~nv).sum(axis=1, keepdims=True)
    ar = rankdata(np.where(nv, av, -np.inf), axis=1) - off
    br = rankdata(np.where(nv, bv, -np.inf), axis=1) - off
    arc = np.where(nv, ar, 0.0)
    arc = arc - arc.sum(axis=1, keepdims=True) / np.maximum(cnt, 1)[:, None]
    brc = np.where(nv, br, 0.0)
    brc = brc - brc.sum(axis=1, keepdims=True) / np.maximum(cnt, 1)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        ic = (arc * brc * nv).sum(axis=1) / np.sqrt((arc**2 * nv).sum(axis=1) * (brc**2 * nv).sum(axis=1))
    return pd.Series(ic, index=a.index).where(cnt >= 50)
def factor_stat(factor_df, forward_ret):
    cd = factor_df.index.intersection(forward_ret.index)
    cc = factor_df.columns.intersection(forward_ret.columns)
    ic_series = _rowwise_spearman(factor_df.loc[cd, cc], forward_ret.loc[cd, cc]).dropna()
    ic_mean, ic_std = ic_series.mean(), ic_series.std()
    win_rate = ((ic_series > 0).mean() if ic_mean > 0 else (ic_series < 0).mean()) * 100
    ttest_1samp(ic_series.values, 0)
    return {
        'ic_mean': ic_mean,
        'ic_ir': ic_mean / ic_std if ic_std > 0 else 0,
        'win': win_rate,
        'n_days': len(ic_series),
    }
def make_forward_return(rp, hold, lag):
    F = rp.shift(-lag - 1)
    for k in range(1, hold):
        F = F + rp.shift(-lag - 1 - k)
    return F / hold if hold > 1 else F
def calc_metrics(dr):
    n = len(dr)
    return {'ann': dr.sum() / n * ANNUAL_DAYS} if n else {'ann': np.nan}
# ============ Cell D: 遍历粗筛(joblib + last_date字符串对账) ============
from joblib import Parallel, delayed
forward_ret = make_forward_return(return_panel, HOLD_PERIOD, EXEC_LAG)
fltr_panel = fltr_wide
_FPS = sorted(glob.glob(f'{FACTOR_STORE}/factor*.feather'))
_COLS = ['factor', 'last_date', 'RankIC', 'ICIR', 'Win', 'Days', 'maxGn', *[f'G{g}_ann' for g in range(1, N_GROUPS + 1)]]
_CSV = f"{FACTOR_STORE}/factor_roll{ROLL_WINDOW}.csv"
_SF = f"{FACTOR_STORE}/factor_sum.csv"
_SUM_HEADER = 'factor,last_date,RankIC,ICIR,Win,Days,Gn,maxGn'
def _factor_name(_fp):
    return os.path.splitext(os.path.basename(_fp))[0]
def _norm_ld(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ''
    return str(x).strip().split('.')[0]
def _feather_last_date(_fp):
    _d = pl.read_ipc(_fp, columns=['trade_date'])
    return pd.to_datetime(_d['trade_date'].max()).strftime('%Y%m%d')
def _sift_one(_fp):
    import warnings as _w
    _w.filterwarnings('ignore')
    _name = _factor_name(_fp)
    try:
        _sch = pl.read_ipc_schema(_fp)
        _vc = [c for c in _sch if c not in ('trade_date', 'ts_code')][0]
        _raw = pl.read_ipc(_fp, columns=['trade_date', 'ts_code', _vc]).to_pandas()
        _raw['trade_date'] = pd.to_datetime(_raw['trade_date'])
        factor = _raw.pivot(index='trade_date', columns='ts_code', values=_vc).sort_index().loc[return_panel.index.min():]
        if ROLL_WINDOW > 1:
            factor = factor.rolling(ROLL_WINDOW, min_periods=max(1, ROLL_WINDOW // 2)).mean()
        factor = factor.reindex(columns=return_panel.columns)
        cut_pos = max(0, len(factor.index) - (HOLD_PERIOD + EXEC_LAG + 1))
        factor = factor.loc[:factor.index[cut_pos]]
        fr = forward_ret.loc[:factor.index[cut_pos]]
        _fe = fltr_panel.reindex(fr.index).fillna(False)
        fr = fr.where(_fe)
        factor = factor.where(_fe.reindex(factor.index).fillna(False))
        cc = factor.columns.intersection(fr.columns)
        f_eval, fr_eval = factor[cc], fr[cc]
        lo = f_eval.quantile(MIN, axis=1)
        hi = f_eval.quantile(MAX, axis=1)
        f_eval = f_eval.clip(lower=lo, upper=hi, axis=0)
        st = factor_stat(f_eval, fr_eval)
        mask = f_eval.notna() & fr_eval.notna()
        _cnt = mask.sum(axis=1)
        _gsz = (_cnt // N_GROUPS).where(_cnt >= N_GROUPS * 5)
        _gid = ((f_eval.where(mask).rank(axis=1, method='first') - 1).floordiv(_gsz, axis=0) + 1).clip(upper=N_GROUPS).where(mask)
        gdf = pd.DataFrame(
            {f'G{g}': fr_eval.where(_gid == g).mean(axis=1) for g in range(1, N_GROUPS + 1)},
            index=f_eval.index,
        ).loc[_gsz.notna()]
        g_ann = [calc_metrics(gdf[f'G{g}'].dropna())['ann'] for g in range(1, N_GROUPS + 1)]
        best_g = int(np.argmax(g_ann)) + 1
        best = max(g_ann)
        _ld = _raw['trade_date'].max().strftime('%Y%m%d')
        if best >= PRINT_TH:
            _top3 = sorted(range(1, N_GROUPS + 1), key=lambda g: -g_ann[g - 1])[:3]
            print(
                f"{_name}: Best=G{best_g} {best:.2%} | ICIR {st['ic_ir']:.2f} | "
                + " ".join(f"G{g}={g_ann[g-1]:.1%}" for g in _top3),
                flush=True,
            )
        return (
            _name, _ld,
            f"{st['ic_mean']:.2%}", f"{st['ic_ir']:.2f}", f"{st['win']:.2f}%", st['n_days'],
            f"{best:.2%}", *[f"{a:.2%}" for a in g_ann],
        )
    except Exception as e:
        print(f"[ERR] {_name}: {type(e).__name__}: {e}", flush=True)
        return (_name, 'ERR', *[''] * 5, *[''] * N_GROUPS)
def _factor_sort_key(name):
    nums = re.findall(r'\d+', str(name))
    return (int(nums[0]) if nums else 10**12, str(name))
def _save():
    try:
        rows = [_fmt_rows[k] for k in sorted(_fmt_rows, key=_factor_sort_key)]
        _df = pd.DataFrame(rows, columns=_COLS)
        _tmp = _CSV + '.tmp'
        _df.to_csv(_tmp, index=False, encoding='utf-8-sig')
        os.replace(_tmp, _CSV)
    except Exception as _e:
        print(f"[CSV落盘失败] {type(_e).__name__}: {_e}", flush=True)
_book = {}
if os.path.exists(_CSV):
    _b = pd.read_csv(_CSV, dtype=str)
    if list(_b.columns) == _COLS:
        for r in _b.itertuples(index=False):
            _book[r.factor] = dict(zip(_COLS, r))
    else:
        print("[粗筛] 账本列序不符, 弃用重算一遍建新账本", flush=True)
_todo, _fmt_rows, _LASTdates = [], {}, []
for _fp in _FPS:
    _name = _factor_name(_fp)
    _ld_fmt = _feather_last_date(_fp)
    _LASTdates.append(_ld_fmt)
    _old = _book.get(_name)
    if (
        _old is not None
        and _norm_ld(_old.get('last_date')) == _ld_fmt
        and _norm_ld(_old.get('last_date')) != 'ERR'
        and str(_old.get('maxGn', '')).strip() != ''
    ):
        _fmt_rows[_name] = tuple(_old[c] for c in _COLS)
    else:
        _todo.append(_fp)
_latest = max(_LASTdates) if _LASTdates else None
print(
    f"[粗筛] 共{len(_FPS)} | 账本未过期跳过{len(_FPS)-len(_todo)} | 待算{len(_todo)} | 因子批量最新日期: {_latest}",
    flush=True,
)
_save()
if _todo:
    for _r in tqdm(
        Parallel(n_jobs=16, inner_max_num_threads=2, batch_size=1, return_as='generator_unordered')(
            delayed(_sift_one)(_fp) for _fp in _todo
        ),
        total=len(_todo), desc='粗筛', unit='个',
    ):
        _fmt_rows[_r[0]] = tuple(_r[:len(_COLS)])
        _save()
else:
    print("[粗筛] 全部因子已是最新, 跳过计算", flush=True)
print(f"粗筛完成 {len(_fmt_rows)}个 | print门槛{PRINT_TH:.0%}")
_top = []
for n, rowf in _fmt_rows.items():
    try:
        _gv = [float(str(rowf[7 + i]).rstrip('%')) / 100 for i in range(N_GROUPS)]
    except (TypeError, ValueError):
        continue
    _b = max(_gv)
    if _b >= PRINT_TH:
        _top.append((n, f"G{_gv.index(_b) + 1}", _b, rowf))
_top = sorted(_top, key=lambda x: -x[2])[:20]
print(
    f"Top{len(_top)}(全组年化≥{PRINT_TH:.0%}, 按maxGn降序): "
    + (", ".join(f"{n}({g},{v:.2%})" for n, g, v, r in _top) or "无")
)
_block = [f"==== ROLL={ROLL_WINDOW} | 门槛{PRINT_TH:.0%} | {datetime.datetime.now():%Y%m%d %H:%M} | {len(_top)}个 ===="]
for n, g, v, rowf in _top:
    _block.append(','.join([
        str(rowf[0]), str(rowf[1]), str(rowf[2]), str(rowf[3]),
        str(rowf[4]), str(rowf[5]), g, str(rowf[6]),
    ]))
_old = open(_SF, encoding='utf-8-sig').read() if os.path.exists(_SF) else ''
_out, _skip = [_SUM_HEADER], False
for _l in _old.splitlines():
    if _l.startswith('==== ROLL='):
        _skip = _l.startswith(f'==== ROLL={ROLL_WINDOW} ')
    if _l.strip() == _SUM_HEADER or _l.strip().startswith('factor,last_date,'):
        continue
    if _l.strip() and not _skip:
        _out.append(_l)
_out += _block
open(_SF, 'w', encoding='utf-8-sig').write('\n'.join(_out) + '\n')
print(f"汇总已更新: {_SF} | ROLL={ROLL_WINDOW}块{len(_top)}行 | 各roll参数各一块", flush=True)
# 注：部分内容可能由AI生成
