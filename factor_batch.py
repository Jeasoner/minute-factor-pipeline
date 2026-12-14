# factor_batch.py — 夜间批产因子值feather（长表: trade_date/ts_code/factorN, 非NaN行）— flush合并修复版 20260928
# 【批次兼容】def区可放任意批次: 函数名 calc_factorN 自动注册, 落盘名 factorN 自动跟, 其余零改动
#   换批次三步: ①def区整体替换 ②按新def数据需求调 LOAD_SNAP/LOAD_BOOK/LOAD_OF ③TRY_DAYS=22试跑验报错, 通了改None正式跑
# 【断点续跑】重启自动跳过已算日期(逐因子读已拥有日期集合取交集, 只认当前批次feather), 全部完成则直接退出
#   形参纪律: def形参名必须严格用契约名(bid_packs/bidpx_packs/offer_packs/offerpx_packs/tb_pack/snap_pack/wavg_pack/of_pack/no_pack/amt_pack/ntr_pack), 拼错走**kwargs→静默全NaN
# 【flush语义(已修)】原版=每N天增量段覆盖写整个文件(文件=滑动窗口, 前段全丢); 现版=读旧feather合并去重(同日票新值覆盖旧值)后写, 文件单调增长, 中途死最多丢N天, 边批产边回测随时可读
# 用法: TRY_DAYS=22 试跑(全部因子前22个交易日, 验def报错与数据需求) → 通了改None → nohup python factor_batch.py > batch.log 2>&1 & 正式跑
import os, sys, time, shutil
from datetime import datetime
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"): os.environ[v] = "2"
import warnings, numpy as np, pandas as pd, polars as pl
import pyarrow as pa; pa.set_cpu_count(4)
warnings.filterwarnings('ignore')

# ================= 参数区 =================
DATA_DIR = "./data/bar1min"   # DAILY_DATA_PATH不再手填: 由日频快照机制自动管理(OUT_ROOT下 daily_pool_日期.feather, 过期自动从99999999下载覆盖)
START_DATE = "20180101"                       # 因子值起始交易日
OUT_ROOT = "./factor_store_batch"   # 产出: 每因子一个长表feather
DAILY_COLS = ['trade_date','ts_code','ret1','amount','volume','const','active','op','hp','lp','dvd_multi','close_adj','ret','ret_raw','ret_cmp','beta','turn','tcap','mcap']  # 0921完整19列(恢复原版)
AUTO_UPDATE_DAILY = True   # 日频快照自动更新: 扫OUT_ROOT下日期快照, 落后于分钟最新日 → 从99999999复制为最新日期快照并删旧; False=用已有最新快照(无则99999999)
DAILY_LATEST_PATH = './data/daily_pool_99999999.feather'  # 最新池(数据0点前更新, 建议0点后取用)
N_WORKERS = 2 ; FLUSH_EVERY = 100             # 并行进程数(<=30, 避免占满机器核) / 每N天结果刷盘一次(中途死最多丢N天)
LOAD_SNAP, LOAD_BOOK, LOAD_OF  = True, True, True  
OBI_K_LEVELS = 10                              # 盘口档位价/量加载档数(因子最多用前5档)
TRY_DAYS = None                                 # 试跑开关: 只跑前N个交易日(一个月); 通了改 None 跑全量

# ================= 日频基准(精简自0921 Cell0.1: 只要交易日+全市场票池) =================
def get_latest_trade_date():
    dates = [f[:-8] for f in os.listdir(f"{DATA_DIR}/totalvolumetrade") if f.endswith('.feather') and f[:-8].isdigit() and len(f[:-8]) == 8]
    if not dates: raise FileNotFoundError("未找到任何分钟数据文件！")
    return max(dates)
def _resolve_daily_path(_latest):
    # 三步: ①有最新交易日快照→直接用不下载 ②没有→99999999下载 ③其余日期快照→删, 目录永远只留最新一份
    os.makedirs(OUT_ROOT, exist_ok=True)   # 整个存储目录被删也能从零自愈
    _want = f'daily_pool_{_latest}.feather'
    _snaps = sorted(f for f in os.listdir(OUT_ROOT) if f.startswith('daily_pool') and f != 'daily_pool_99999999.feather')
    if not AUTO_UPDATE_DAILY:   # 纯读: 用已有最新快照, 没有才退99999999
        return f"{OUT_ROOT}/{_snaps[-1]}" if _snaps else DAILY_LATEST_PATH
    if _want not in _snaps:
        shutil.copy(DAILY_LATEST_PATH, f"{OUT_ROOT}/{_want}")
        print(f"[日频更新] {_snaps[-1] if _snaps else '无快照'} → {_want} (源: 99999999)", flush=True)
    else:
        print(f"[日频] 快照已是最新: {_want}", flush=True)
    for _s in _snaps:
        if _s != _want: os.remove(f"{OUT_ROOT}/{_s}")
    return f"{OUT_ROOT}/{_want}"
def load_daily_base():
    global DAILY_DATA_PATH
    END_DATE = get_latest_trade_date()
    DAILY_DATA_PATH = _resolve_daily_path(END_DATE)
    df_pl = (pl.read_ipc(DAILY_DATA_PATH, columns=DAILY_COLS).filter(pl.col('active') == True)
        .with_columns(pl.col('trade_date').cast(pl.Utf8).str.to_date('%Y%m%d').alias('trade_date'))
        .filter(pl.col('trade_date') <= pd.Timestamp(END_DATE).date())
        .filter(pl.col('hp') != pl.col('lp')))
    universe = sorted(df_pl['ts_code'].unique())
    print(f"日频基准完成 | 股票池: {len(universe)} | 分钟数据截至: {END_DATE} | 源: {DAILY_DATA_PATH.split('/')[-1]}", flush=True)
    return universe

# ================= Cell2.2 加载层(0921原样; orderflow/LOAD_OF裁除) =================
def cross_zscore(df):
    mean = df.mean(axis=1); std = df.std(axis=1).replace(0, np.nan)
    return df.sub(mean, axis=0).div(std, axis=0)
def get_trade_dates(start, end):
    dates = [f[:-8] for f in sorted(os.listdir(f"{DATA_DIR}/totalvolumetrade")) if f.endswith('.feather')]
    return [d for d in dates if start <= d <= end]
def _hhmmss(col):
    if pd.api.types.is_datetime64_any_dtype(col):
        t = pd.DatetimeIndex(col); return (t.hour*10000 + t.minute*100 + t.second).to_numpy()
    v = pd.to_numeric(col, errors='coerce').to_numpy(); return (v.astype(np.int64) % 1_000_000)
def _read_wide_feather(path):
    if not os.path.exists(path): return None, None, None
    _fld, _f = path.split('/')[-2:]
    df = pl.read_ipc(path)
    stock_cols = [c for c in df.columns if c != 'datetime']
    return df.get_column('datetime').to_pandas(), df.select(stock_cols).to_numpy(), stock_cols
def _acc_to_permin(arr):  # 累计->每分钟净额; 零成交NaN按ffill(累计不变), 首根NaN->0
    a = pd.DataFrame(arr).ffill().fillna(0.0).to_numpy()
    per = np.empty_like(a); per[0] = a[0]; per[1:] = np.diff(a, axis=0)
    return np.clip(per, 0, None)
def load_volume(date):  # totalvolumetrade: 累计量->分钟净量
    dt, arr, cols = _read_wide_feather(f"{DATA_DIR}/totalvolumetrade/{date}.feather")
    if arr is None: return None
    per = np.empty_like(arr, dtype=np.float64); per[0] = arr[0]; per[1:] = np.diff(arr, axis=0); np.clip(per, 0, None, out=per)
    return dt, per, cols
def load_price(date): return _read_wide_feather(f"{DATA_DIR}/lastpx/{date}.feather")
def load_amt_permin(date):
    dt, arr, cols = _read_wide_feather(f"{DATA_DIR}/totalvaluetrade/{date}.feather")
    if arr is None: return None
    return dt, _acc_to_permin(arr.astype(np.float64)), cols
def load_ntr_permin(date):
    dt, arr, cols = _read_wide_feather(f"{DATA_DIR}/numtrades/{date}.feather")
    if arr is None: return None
    return dt, _acc_to_permin(arr.astype(np.float64)), cols
def load_snap(field, date):
    dt, arr, cols = _read_wide_feather(f"{DATA_DIR}/{field}/{date}.feather")
    if arr is None: return None
    return dt, arr.astype(np.float64), cols
def load_openpx(date): return load_snap('openpx', date)
def load_highpx(date): return load_snap('highpx', date)
def load_lowpx(date): return load_snap('lowpx', date)
def load_preclosepx(date): return load_snap('preclosepx', date)
def load_midprice(date): return load_snap('midprice', date)
def load_snap_pack(date):  # 快照打包, 任一缺失整包None
    keys = ['openpx', 'highpx', 'lowpx', 'preclosepx', 'midprice']
    parts = [fn(date) for fn in (load_openpx, load_highpx, load_lowpx, load_preclosepx, load_midprice)]
    if any(p is None for p in parts): return None
    return {**{k: p[1] for k, p in zip(keys, parts)}, 'dt': parts[0][0], 'cols': parts[0][2]}
def load_bookpx(date, side, k): return load_snap(f'{side}price{k}', date)
def load_bookqty(date, side, k): return load_snap(f'{side}orderqty{k}', date)
def load_numorders0(date, side='bid'): return load_snap(f'{side}numorders0', date)
def load_totalbookqty(date, side='bid'): return load_snap(f'total{side}qty', date)
def load_wavgpx(date, side='bid'): return load_snap(f'weightedavg{side}px', date)
def load_book_packs(date, k_levels=OBI_K_LEVELS):
    return {'bid_packs': [load_bookqty(date, 'bid', k) for k in range(k_levels)], 'offer_packs': [load_bookqty(date, 'offer', k) for k in range(k_levels)]}
def load_bookpx_packs(date, k_levels=OBI_K_LEVELS):
    return {'bidpx_packs': [load_bookpx(date, 'bid', k) for k in range(k_levels)], 'offerpx_packs': [load_bookpx(date, 'offer', k) for k in range(k_levels)]}
def load_tb_packs(date):
    tb = load_totalbookqty(date, 'bid'); to = load_totalbookqty(date, 'offer')
    if tb is None or to is None: return {'tb_pack': None}
    return {'tb_pack': (tb[1], to[1], tb[2], to[2])}
# ---------- 逐笔委托类(object串, 解析规则特殊) ----------
def load_orderflow(date, side='b'):  # orderqty_b0/s0: 逐笔委托量串(object原样, 禁to_numeric); 解析[float(x) for x in cell.split('|')] -> 该分钟买/卖向逐笔委托量(股), ≤50笔截断
    path = f"{DATA_DIR}/{'orderqty_b0' if side == 'b' else 'orderqty_s0'}/{date}.feather"
    if not os.path.exists(path): return None
    df = pd.read_feather(path)
    if df.empty: return None
    cols = [str(c) for c in df.columns if c != 'datetime']
    return df['datetime'].to_numpy(), df[cols].to_numpy(object), cols
def load_of_packs(date):  # 双侧逐笔委托packs
    b, s = load_orderflow(date, 'b'), load_orderflow(date, 's')
    if b is None or s is None: return {'of_pack': None}
    return {'of_pack': (b[1], s[1], b[2])}
def _of_sum(arr, idx=None):  # 逐笔委托串矩阵(object, cell='a|b|c')→每分钟委托总量矩阵(float); 契约: of_pack原样串, def自解析; 空cell→NaN
    a = arr[:, idx] if idx is not None else arr
    return np.array([[sum(map(float, cell.split('|'))) if isinstance(cell, str) and cell.strip() else (0.0 if isinstance(cell, str) else np.nan) for cell in row] for row in a])

# ================= 因子def区 =================
# calc_factorN(vol_pack, px_pack, universe, **kwargs) 系列函数放此处（任意批次）
# 自动注册: MINUTE_FACTOR_DEFS 按函数名前缀 calc_factor 收集, 落盘名 factorN 自动跟
# 形参契约: bid_packs/bidpx_packs/offer_packs/offerpx_packs/tb_pack/snap_pack/wavg_pack/of_pack/no_pack/amt_pack/ntr_pack
# ====================================================

def calc_factor901(vol_pack, px_pack, universe, amt_pack=None, **kwargs):
    """test901 量加权收盘偏离"""
    V, P = vol_pack[1], px_pack[1]
    vw = np.nansum(V * P, axis=0) / np.maximum(np.nansum(V, axis=0), 1e-9)
    out = P[-1] / np.maximum(vw, 1e-9) - 1.0
    return pd.Series(out, index=list(px_pack[2])).replace([np.inf, -np.inf], np.nan).reindex(list(universe))

def calc_factor902(vol_pack, px_pack, universe, of_pack=None, snap_pack=None, **kwargs):
    """test902 逐笔委托买卖比(解析object串)"""
    if of_pack is None or of_pack[0] is None: return pd.Series(np.nan, index=list(universe))
    b, s_, c_ = of_pack
    def _sum(a):
        return np.array([[sum(map(float, cell.split('|'))) if isinstance(cell, str) and cell.strip() else 0.0 for cell in row] for row in a])
    bs = _sum(b); ss = _sum(s_)
    tot_b, tot_s = bs.sum(axis=0), ss.sum(axis=0)
    out = (tot_b - tot_s) / np.maximum(tot_b + tot_s, 1e-9)
    return pd.Series(out, index=[str(c) for c in c_]).replace([np.inf, -np.inf], np.nan).reindex(list(universe))

# ================= 注册中心与单日调度（0921原样, 裁剪处已注明） =================
SKIP_MINUTE_CALC = False
MINUTE_FACTOR_DEFS = {n[5:]: {'func': f, 'params': {}} for n, f in list(globals().items()) if n.startswith('calc_factor') and callable(f)}
ACTIVE_MINUTE_FACTORS = list(MINUTE_FACTOR_DEFS)
_PROGRESS_FILE = f"{OUT_ROOT}/_progress_{abs(hash(tuple(sorted(MINUTE_FACTOR_DEFS)))) % 10**10}.txt"   # 断点水位线: 按def区名单指纹分文件, 换批次自动重置
# ---- 参数网格变体展开: 同def多参数批量注册(每变体独立feather) —— 例: PARAM_GRID = {'factor27': {'q': [0.6, 0.75, 0.9], 'win': [10, 20]}} → 6个变体
from itertools import product as _prod
PARAM_GRID = {}
if PARAM_GRID:
    _exp = {}
    for _name, _cfg in MINUTE_FACTOR_DEFS.items():
        _grid = PARAM_GRID.get(_name)
        if not _grid: _exp[_name] = _cfg; continue
        _keys = list(_grid)
        for _combo in _prod(*[_grid[k] for k in _keys]):
            _pd = dict(zip(_keys, _combo))
            _tag = '_'.join(f'{k}{v:g}' if isinstance(v, (int, float)) else f'{k}{v}' for k, v in _pd.items())
            _exp[f'{_name}_{_tag}'] = {'func': _cfg['func'], 'params': {**_pd, 'cfg': {'params': _pd}}}   # 双喂: 形参型def吃前者, cfg型def吃后者
    MINUTE_FACTOR_DEFS = _exp; ACTIVE_MINUTE_FACTORS = list(_exp)
    print(f"[变体展开] {len(MINUTE_FACTOR_DEFS)}个注册项 (网格: {PARAM_GRID})", flush=True)
def process_one_day(date, universe=None, minute_factors=None):  # 统一签名, 开关制加载
    import warnings as _w; _w.filterwarnings('ignore')
    if SKIP_MINUTE_CALC: return {'date': date}
    universe = ALL_STOCKS_UNIVERSE if universe is None else universe
    minute_factors = ACTIVE_MINUTE_FACTORS if minute_factors is None else minute_factors
    try:
        vol_pack, px_pack = load_volume(date), load_price(date)
        if vol_pack is None or px_pack is None: return None
        amt_pack, ntr_pack = load_amt_permin(date), load_ntr_permin(date)
        extra = {}
        if LOAD_SNAP:
            extra['snap_pack'] = load_snap_pack(date)
            extra['midprice_pack'] = load_midprice(date)   # 中间价
            _wbs = load_wavgpx(date, 'bid'); _wos = load_wavgpx(date, 'offer')
            extra['wavg_pack'] = None if _wbs is None or _wos is None else (_wbs[1], _wos[1], _wbs[2])
            # 裁剪: midprice_pack/wavgpx_pack 仅个别因子需要, 按开关加载(省2文件/日IO)
        if LOAD_BOOK:
            extra.update(load_book_packs(date) or {})                  # 十档挂单量
            extra.update(load_tb_packs(date) or {})                    # 买卖总挂单量
            extra.update(load_bookpx_packs(date) or {})    # 十档价(逐笔类因子需要)
            _nb = load_snap('bidnumorders0', date); _no = load_snap('offernumorders0', date)
            extra['no_pack'] = None if (_nb is None or _nb[1] is None or _no is None or _no[1] is None) else (_nb[1], _no[1], _nb[2])
        if LOAD_OF:
            extra.update(load_of_packs(date) or {})    # 逐笔委托(买卖双向)
        result = {'date': date}
        for name in minute_factors:
            cfg = MINUTE_FACTOR_DEFS.get(name)
            if cfg is None: raise KeyError(f"{name} 未注册")
            try:
                result[name] = cfg['func'](vol_pack, px_pack, universe, amt_pack=amt_pack, ntr_pack=ntr_pack, **extra, **cfg['params'])
            except Exception as e:
                result.setdefault('_errs', []).append((name, str(e)[:100]))   # 收集→主进程聚合定位, 不刷屏
                result[name] = None
        return result                              # ← for 循环外、try 内, 缩进 8 格
    except Exception as e:
        print(f"{date} 出错: {e}"); return None    # ← 外层 except 保留, 缩进 4 格
def _safe_day(d):
    try: return process_one_day(d)
    except Exception as e: print(f"{d} 异常: {e}", flush=True); return None
def _to_trade_ts(d): return pd.to_datetime(str(d), format='%Y%m%d') if isinstance(d, (str, int)) else pd.Timestamp(d)
def _pairs_to_long(pairs, name):  # (date, Series)列表 -> 长表(trade_date/ts_code/name, 非NaN)
    frames = []
    for d, s in pairs:
        f = s.dropna()
        if f.empty: continue
        frames.append(pd.DataFrame({'trade_date': _to_trade_ts(d), 'ts_code': f.index, name: f.to_numpy(dtype=np.float64)}))
    return pd.concat(frames, ignore_index=True).sort_values(['trade_date', 'ts_code']).reset_index(drop=True) if frames else pd.DataFrame(columns=['trade_date', 'ts_code', name])
def _collect(outs, factor_lists):
    for res in outs:
        if res is None: continue
        for name in ACTIVE_MINUTE_FACTORS:
            if name in res and res[name] is not None: factor_lists[name].append((res['date'], res[name]))

# ================= 主流程 =================
def run(universe, dates, n_jobs, verbose):
    os.makedirs(OUT_ROOT, exist_ok=True)
    # ---- 断点续跑: 并集判定——某天只要任一因子feather拥有该天即跳过(守卫严因子全NaN天无行→该天重算→flush合并幂等) ----
    _have = None
    for _f in sorted(os.listdir(OUT_ROOT)):
        if not _f.endswith('.feather') or _f[:-8] not in MINUTE_FACTOR_DEFS: continue
        _ds = set(pl.read_ipc(f"{OUT_ROOT}/{_f}", columns=['trade_date']).select(pl.col('trade_date').unique()).to_series())
        _have = _ds if _have is None else (_have | _ds)   # 并集(交集会被守卫严的短日期集因子拖回18年)
    if _have:
        _skip = [d for d in dates if pd.Timestamp(d) in _have]
        dates = [d for d in dates if pd.Timestamp(d) not in _have]
        if _skip:
            _mx = max(_skip)
            print(f"[断点] 文件已拥有{len(_skip)}天(至{_mx}), 本次实算{len(dates)}天" + (" (含补洞)" if len(dates) and min(dates) < min(_skip) else ""), flush=True)
    if not dates:
        print("[断点] 全部日期已完成, 无需计算", flush=True); return
    factor_lists = {name: [] for name in ACTIVE_MINUTE_FACTORS}
    from joblib import Parallel, delayed
    from tqdm.auto import tqdm
    tasks = list(dates)
    global _ERR_AGG; _ERR_AGG = {}
    res = Parallel(n_jobs=n_jobs, inner_max_num_threads=1, return_as='generator_unordered')(delayed(_safe_day)(d) for d in tasks)
    pbars = {n: tqdm(total=len(tasks), desc=f"{n}→待跑", position=i, disable=None, dynamic_ncols=True) for i, n in enumerate(ACTIVE_MINUTE_FACTORS)}
    pbar_main = tqdm(total=len(tasks), desc='总进度', position=len(ACTIVE_MINUTE_FACTORS), disable=None, dynamic_ncols=True)
    for i, r in enumerate(res, 1):
        if r:
            cur = r['date']
            for _en, _em in r.pop('_errs', []):
                _key = (_en, _em.split(':')[0][:40])
                if _key not in _ERR_AGG: _ERR_AGG[_key] = [0, cur, _em]
                _ERR_AGG[_key][0] += 1
            for name in ACTIVE_MINUTE_FACTORS:
                if name in r and r[name] is not None:
                    factor_lists[name].append((r['date'], r[name]))
                    pbars[name].update(1); pbars[name].set_description(f"{name}→{cur}")   # 条上直接标最新日期
        pbar_main.update(1)
        if i % FLUSH_EVERY == 0:
            _flush(factor_lists, verbose=False)
            print(f"--- 刷盘 {i}/{len(tasks)} | " + " ".join(f"{n}→{p[-1][0] if p else '未产出'}" for n, p in factor_lists.items()), flush=True)
    pbar_main.close()
    for pb in pbars.values(): pb.close()
    _flush(factor_lists, verbose=verbose)
    if _ERR_AGG:
        print(f"[异常汇总] {len(_ERR_AGG)}类因子级故障(def问题, 非数据抖动):", flush=True)
        for (_en, _et), (c, fd, fm) in sorted(_ERR_AGG.items(), key=lambda x: -x[1][0]):
            print(f"  {_en}: {c}天全炸 | 首日{fd} | {_et}", flush=True)
    print(f"ALL DONE | {len(tasks)}个交易日 | 产出目录: {OUT_ROOT}", flush=True)

    
def _flush(factor_lists, verbose):
    for name, pairs in factor_lists.items():
        if not pairs: continue
        df = _pairs_to_long(pairs, name)
        if df.empty: continue
        _fp = f"{OUT_ROOT}/{name}.feather"
        if os.path.exists(_fp):  # 合并旧文件: 同(日,票)新值覆盖旧值, 文件单调增长不丢段
            df = pd.concat([pd.read_feather(_fp), df], ignore_index=True).drop_duplicates(
                subset=['trade_date', 'ts_code'], keep='last').sort_values(['trade_date', 'ts_code']).reset_index(drop=True)
        df.to_feather(_fp)
        pairs.clear()
    _mx = max((d for pairs in factor_lists.values() for d, _ in pairs), default=None)
    if _mx is not None: open(_PROGRESS_FILE, 'w').write(str(pd.Timestamp(_mx).strftime('%Y%m%d')))
def main():
    print("读取日频基准...", flush=True)
    universe = load_daily_base()
    globals()['ALL_STOCKS_UNIVERSE'] = universe
    END_DATE = get_latest_trade_date()
    dates = get_trade_dates(START_DATE, END_DATE)
    if TRY_DAYS: dates = dates[:TRY_DAYS]
    print(f"待跑交易日: {len(dates)} ({dates[0]}~{dates[-1]}) | N_WORKERS={N_WORKERS}", flush=True)
    run(universe, dates, N_WORKERS, verbose=True)
if __name__ == '__main__':
    main()
# 注：部分内容可能由AI生成
