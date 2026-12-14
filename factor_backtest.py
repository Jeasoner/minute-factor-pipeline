# Cell 0: 参数+时间窗+日频装配(精简版) + 输出目录 —— 原Cell0.1的十二面板全为计算层服务, 全删
import os; from datetime import datetime
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"): os.environ[v] = "2"
import warnings, numpy as np, pandas as pd, polars as pl
import pyarrow as pa; pa.set_cpu_count(4)
warnings.filterwarnings('ignore'); pd.set_option('display.max_rows', None); pd.set_option('display.max_columns', None)

FACTOR_N =  88   # ←←← 每次只改这里
FACTOR_SIGN = -1  # 因子方向: 1=原方向, -1=全部取负(反向因子, IC/G10/Lazy/散点自动翻转)
FACTOR_SHAPE = 'raw'  # 截面形态: 'raw'=原值 / 'invU'=倒U(中间最大) / 'U'=正U(两端最大); 基于每日截面分位的抛物线映射
FACTOR_STORE = './factor_store_batch'
FACTOR_PATH = f'{FACTOR_STORE}/factor{FACTOR_N}.feather'
DAILY_DATA_PATH = f"{FACTOR_STORE}/" + sorted(f for f in os.listdir(FACTOR_STORE) if f.startswith('daily_pool'))[-1]
RETURN_FIELD, USE_COMPOUND = 'ret1', False  # 收益口径/复利开关(0921口径)
HOLD_PERIOD, EXEC_LAG = 1, 1                   # 持有期/执行滞后(0921口径)
ANNUAL_DAYS, MIN, MAX, N_GROUPS = 240, 0.01, 0.99, 10
ROLL_WINDOW =  10  # 因子值N日滚动均值平滑(平滑口径要求); 1=不平滑

# Cell 0.2: 回测输出目录 —— 放最前, 最早建好; 每次跑实验前刷新, 只建新时间戳文件夹不碰日频
today = datetime.now(); year_month, date_str, timestamp = today.strftime('%Y%m'), today.strftime('%Y%m%d'), today.strftime('%Y%m%d_%H%M%S')
output_dir = f"./output/{year_month}/{date_str}/{timestamp}_factor{FACTOR_N}"; os.makedirs(output_dir, exist_ok=True)

# 时间窗: 直接取因子feather首末日
_lf = pl.read_ipc(FACTOR_PATH)
_mn, _mx = _lf.select(pl.col('trade_date').min().alias('mn'), pl.col('trade_date').max().alias('mx')).row(0)
start_ts, end_ts = pd.Timestamp(_mn), pd.Timestamp(_mx)  # 如需固定回测起点: start_ts = pd.Timestamp('20180601')
START_DATE, END_DATE = f"{start_ts:%Y%m%d}", f"{end_ts:%Y%m%d}"  # Cell3参数导出用

# 日频装配(只装回测所需: 收益面板+股票池; fltr==True池内行+hp!=lp剔一字, 0921口径)
df_pl = (pl.read_ipc(DAILY_DATA_PATH, columns=['trade_date', 'ts_code', RETURN_FIELD, 'active', 'hp', 'lp']).filter(pl.col('active') == True)
    .with_columns(pl.col('trade_date').cast(pl.Utf8).str.to_date('%Y%m%d').alias('trade_date'))
    .filter((pl.col('trade_date') >= start_ts.date()) & (pl.col('trade_date') <= end_ts.date()))
    .filter(pl.col('hp') != pl.col('lp')))
df_daily = df_pl.to_pandas(); df_daily['trade_date'] = pd.to_datetime(df_daily['trade_date'])
return_panel = df_daily.pivot(index='trade_date', columns='ts_code', values=RETURN_FIELD)
fltr_wide = df_daily.pivot(index='trade_date', columns='ts_code', values='active')

print(f"因子值feather全量日期: {START_DATE}~{END_DATE} ({_lf.height}行) | 因子文件: {FACTOR_PATH}")
print(f"参数设置完成 | {START_DATE}~{END_DATE} | 收益口径: {RETURN_FIELD} | 口径: {'复利' if USE_COMPOUND else '单利'} | Output: {output_dir}")

# Cell 1: 功能封装 —— 评价基元: 截面Spearman/收益构造/OLS滚动/内存速览
from scipy.stats import ttest_1samp, rankdata
def _rowwise_spearman(a, b):  # 截面Spearman: numpy rankdata版; 掩码位-inf沉底+秩偏移, inf/NaN/tie语义与pandas逐值一致
    av, bv = a.to_numpy(), b.to_numpy()
    nv = (a.notna() & b.notna()).to_numpy(); cnt = nv.sum(axis=1)
    off = (~nv).sum(axis=1, keepdims=True)
    ar = rankdata(np.where(nv, av, -np.inf), axis=1) - off  # 有效值秩归一到1..cnt
    br = rankdata(np.where(nv, bv, -np.inf), axis=1) - off
    arc = np.where(nv, ar, 0.0); arc = arc - arc.sum(axis=1, keepdims=True) / np.maximum(cnt, 1)[:, None]
    brc = np.where(nv, br, 0.0); brc = brc - brc.sum(axis=1, keepdims=True) / np.maximum(cnt, 1)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        ic = (arc * brc * nv).sum(axis=1) / np.sqrt((arc**2 * nv).sum(axis=1) * (brc**2 * nv).sum(axis=1))
    return pd.Series(ic, index=a.index).where(cnt >= 50)
def factor_stat(factor_df, forward_ret, hold_period=None):
    common_dates = factor_df.index.intersection(forward_ret.index); common_cols = factor_df.columns.intersection(forward_ret.columns)
    ic_series = _rowwise_spearman(factor_df.loc[common_dates, common_cols], forward_ret.loc[common_dates, common_cols]).dropna()
    ic_mean, ic_std = ic_series.mean(), ic_series.std()
    win_rate = ((ic_series > 0).mean() if ic_mean > 0 else (ic_series < 0).mean()) * 100
    t_stat, p_value = ttest_1samp(ic_series.values, 0)
    return {'ic_mean': ic_mean, 'ic_std': ic_std, 'ic_ir': ic_mean / ic_std if ic_std != 0 else 0, 'win_rate': win_rate, 't_stat': t_stat, 'p_value': p_value, 'ic_series': ic_series, 'n_days': len(ic_series)}
def full_time_regression(factor_panel, return_panel):  # 单因子带截距OLS闭式解, 按日向量化
    x = factor_panel; y = return_panel.reindex(index=x.index, columns=x.columns)
    mask = x.notna() & y.notna(); n = mask.sum(axis=1); x = x.where(mask); y = y.where(mask)
    xd, yd = x.sub(x.mean(axis=1), axis=0), y.sub(y.mean(axis=1), axis=0)
    sxx = (xd**2).sum(axis=1); beta = (xd * yd).sum(axis=1) / sxx
    t = beta / np.sqrt(((yd - xd.mul(beta, axis=0))**2).sum(axis=1) / (n - 2) / sxx)
    ok = n >= 30; beta_series, t_series = beta[ok], t[ok]
    return {'beta_mean': beta_series.mean(), 'beta_std': beta_series.std(), 'beta_win_rate': (beta_series > 0).mean(), 't_abs_mean': t_series.abs().mean(), 't_abs_gt2_ratio': (t_series.abs() > 2).mean(), 't_abs_gt3_ratio': (t_series.abs() > 3).mean(), 't_series': t_series, 'beta_series': beta_series}
def make_forward_return(return_panel, hold_period, exec_lag):  # 信号日t -> [t+exec_lag+1, t+exec_lag+hold_period] 日收益单利均值
    if hold_period == 1: return return_panel.shift(-(exec_lag + 1))
    acc = None
    for k in range(hold_period):
        s = return_panel.shift(-(exec_lag + 1 + k)); acc = s if acc is None else acc + s
    return acc / hold_period
def peek(name, obj):  # 内存表格速览: peek('return_panel', return_panel)
    if isinstance(obj, pd.DataFrame):
        mem = obj.memory_usage(deep=True).sum() / 1024**2
        print(f"\n【{name}】{obj.shape[0]}行×{obj.shape[1]}列 | {mem:.0f}MB | index={obj.index.name}, 前2日期: {obj.index[:2].tolist()} | 前3列: {obj.columns[:3].tolist()}")
        print(obj.iloc[:3, :4])
    elif isinstance(obj, dict): print(f"\n【{name}】dict | keys={list(obj.keys())}")
    else: print(f"\n【{name}】{type(obj).__name__} | len={len(obj)}")

# Cell 2: 因子值读取(替代原Cell2计算层) —— 复用Cell0已读的_lf
_val_col = [c for c in _lf.columns if c not in ('trade_date', 'ts_code')][0]
_raw = _lf.to_pandas(); _raw['trade_date'] = pd.to_datetime(_raw['trade_date'])
factor = _raw.pivot(index='trade_date', columns='ts_code', values=_val_col).sort_index()
if ROLL_WINDOW:
    factor = factor.rolling(ROLL_WINDOW, min_periods=max(1, ROLL_WINDOW // 2)).mean()   # 半窗起算, 停牌日不整段丢(0921主表同款)
factor = factor * FACTOR_SIGN                                   # 方向开关: -1=全部取负
if FACTOR_SHAPE != 'raw':                                        # 形态变换: 先SIGN后SHAPE; invU/U为对称映射, 对取负近似不敏感
    _q = factor.rank(axis=1, pct=True, method='first')           # 每日截面分位q∈[0,1], NaN自动跳过
    factor = (4 * _q * (1 - _q)) if FACTOR_SHAPE == 'invU' else ((2 * _q - 1) ** 2)
factor = factor.reindex(columns=return_panel.columns)           # 列集强制对齐收益面板: 存到哪算到哪, 缺票填NaN(不参与rank), 散点段numpy广播不炸
factor_name = f'factor{FACTOR_N}'
ACTIVE_FACTORS = [factor_name]               # 原Cell2.1产物, 2.1已删直接定义
aligned_panels = {factor_name: factor}          # Cell3回归/单因子IC段取数用
print(f"因子面板载入: {factor_name} {factor.shape} | 非空率 {factor.notna().mean().mean():.1%}")


# Cell 3: 因子评价与分组回测 —— 正式参数区 / 宽表直通 / IC与分组向量化 / LSB估计 / 回归与去尖刺
ANNUAL_DAYS = 240; MIN, MAX = 0.01, 0.99; N_GROUPS = 10
PARAMS_TO_EXPORT = {'RETURN_FIELD': RETURN_FIELD, 'USE_COMPOUND': USE_COMPOUND, 'START_DATE': START_DATE,
                     'END_DATE': END_DATE, 'output_dir': output_dir, 'ANNUAL_DAYS': ANNUAL_DAYS, 'MIN': MIN, 'MAX': MAX,
                     'N_GROUPS': N_GROUPS, 'HOLD_PERIOD': HOLD_PERIOD, 'EXEC_LAG': EXEC_LAG, 'ACTIVE_FACTORS': ACTIVE_FACTORS, 
                     'FACTOR_N': FACTOR_N, 'FACTOR_SIGN': FACTOR_SIGN, 'FACTOR_SHAPE': FACTOR_SHAPE, 'ROLL_WINDOW': ROLL_WINDOW}  # 单因子读档模式, 原多因子/TORCH/LGBM参数全删
return_panel = return_panel.loc[start_ts:end_ts]  # 旧L649的11M行pivot→零成本切片
fltr_panel = fltr_wide.loc[start_ts:end_ts]       # 旧L650同上
forward_ret = make_forward_return(return_panel, HOLD_PERIOD, EXEC_LAG)  # 只建一次(旧L651/L696重复建, 条⑥)
future_return_panel = forward_ret  # 全长未掩码版给回归用(=旧L696); 后续截尾/掩码都是重绑定, 不影响此引用
cut_pos = max(0, len(factor.index) - (HOLD_PERIOD + EXEC_LAG + 1)); valid_end_date = factor.index[cut_pos] if cut_pos < len(factor.index) else factor.index[-1]
factor_lazy = factor.where(fltr_panel.reindex(factor.index).fillna(False))  # 全长+fltr掩码, 喂懒人(不随HOLD截尾)
forward_ret = forward_ret.loc[:valid_end_date]; factor = factor.loc[:valid_end_date]  # 截尾仅服务估计层, 与forward_ret行对齐
fltr_eval = fltr_panel.reindex(forward_ret.index).fillna(False)
forward_ret = forward_ret.where(fltr_eval); factor = factor.where(fltr_eval)
print(f"Eval days: {len(forward_ret)}, Pool size based on fltr")
common = factor.columns.intersection(forward_ret.columns)
factor_eval = factor[common].copy(); forward_ret_eval = forward_ret[common].copy()
lo = factor_eval.quantile(MIN, axis=1); hi = factor_eval.quantile(MAX, axis=1); factor_eval = factor_eval.clip(lower=lo, upper=hi, axis=0)  # 截面Winsorize
stats = factor_stat(factor_eval, forward_ret_eval); ic_series = stats['ic_series']
print(f"Rank IC: {stats['ic_mean']*100:.2f}%, ICIR: {stats['ic_ir']:.2f}, Win: {stats['win_rate']:.1f}%, Days: {stats['n_days']}")
# ---- 分组回测(条③: 逐日循环→秩分组矩阵, 仿真实测12x, 与旧循环逐格一致) ----
mask = factor_eval.notna() & forward_ret_eval.notna()
_cnt = mask.sum(axis=1)
_gsz = (_cnt // N_GROUPS).where(_cnt >= N_GROUPS * 5)  # 每日组大小; 薄日子(<N_GROUPS*5只)剔除与旧版同
_gid = ((factor_eval.where(mask).rank(axis=1, method='first') - 1).floordiv(_gsz, axis=0) + 1).clip(upper=N_GROUPS).where(mask)  # 联合有效集排名, 1..N_GROUPS, 末组收余数
group_df = pd.DataFrame({f'G{g}': forward_ret_eval.where(_gid == g).mean(axis=1) for g in range(1, N_GROUPS + 1)}, index=factor_eval.index).loc[_gsz.notna()]
lsb = {'long': group_df['G10'], 'short': group_df['G1'], 'balance': 0.5 * (group_df['G10'] - group_df['G1'])}  # LSB=分组同口径估计器(信号每天值多少), 非路径模拟
print(f"Backtest: {len(group_df)} days | LSB为分组派生估计器: Long=G10, Short=G1, Balance=0.5x(G10-G1)")
# ---- 全时间回归 + 单因子IC + 因子相关性 ----
reg = {}
for f in ACTIVE_FACTORS:
    if f in aligned_panels: reg[f] = full_time_regression(aligned_panels[f], future_return_panel)
    else: print(f"⚠️ {f} 不在 aligned_panels 中，跳过回归")
def print_reg_stats(name, stats):
    if stats is None: print(f"【{name}】: 无数据"); return
    print(f"【{name}】因子收益率均值: {stats['beta_mean']*100:.4f}% | 胜率: {stats['beta_win_rate']*100:.1f}% | |t|均值: {stats['t_abs_mean']:.2f} | |t|>2占比: {stats['t_abs_gt2_ratio']*100:.1f}% | |t|≥3占比: {stats['t_abs_gt3_ratio']*100:.1f}%")
for f in ACTIVE_FACTORS: print_reg_stats(f, reg.get(f))
reg_stats = full_time_regression(factor, future_return_panel)
for f in ACTIVE_FACTORS:
    if f in aligned_panels: _st = factor_stat(aligned_panels[f].loc[factor_eval.index, factor_eval.columns], forward_ret_eval); print(f"{f} 单因子: IC={_st['ic_mean']*100:.2f}%, ICIR={_st['ic_ir']:.2f}, Win={_st['win_rate']:.1f}%")
_ts_corr = pd.DataFrame(np.eye(len(ACTIVE_FACTORS)), index=ACTIVE_FACTORS, columns=ACTIVE_FACTORS)  # 时序相关矩阵(对角线1)
_ts_lines = []
for i in range(len(ACTIVE_FACTORS)):
    for j in range(i + 1, len(ACTIVE_FACTORS)):
        a, b = ACTIVE_FACTORS[i], ACTIVE_FACTORS[j]
        v = aligned_panels[a].corrwith(aligned_panels[b]).mean(); _ts_corr.loc[a, b] = _ts_corr.loc[b, a] = v
        _ts_lines.append(f"{a} vs {b}: {v:.4f}")
        print(_ts_lines[-1])
_y2r = {}
for y in sorted(factor_lazy.index.year.unique()):
    sub = {k: v[v.index.year == y] for k, v in aligned_panels.items()}
    _y2r[y] = " | ".join(f"{a}~{b}: {sub[a].corrwith(sub[b]).mean():.3f}"
                         for i, a in enumerate(ACTIVE_FACTORS) for b in ACTIVE_FACTORS[i+1:])
_ys = list(_y2r)
for c in range(0, len(_ys), 3):
    print("    " + "   ||   ".join(f"{y} | {_y2r[y]}" for y in _ys[c:c+3]))
def spike_test(daily_ret, name='策略', k=5):  # 去掉最佳k天后的年化, 检验收益是否依赖尖刺日
    r = daily_ret.dropna()#; ann = lambda x: (1 + x).prod() ** (ANNUAL_DAYS / len(x)) - 1
    ann = lambda x: ((1 + x).prod() ** (ANNUAL_DAYS / len(x)) - 1) if USE_COMPOUND else x.sum() / len(x) * ANNUAL_DAYS
    top = r.nlargest(k); r_ex = r.copy(); r_ex[top.index] = 0.0; total = (1 + r).prod() - 1 if USE_COMPOUND else r.sum()
    _msg = f"【{name}】全期年化 {ann(r):.2%} → 去最佳{k}天 {ann(r_ex):.2%} (损失 {ann(r)-ann(r_ex):+.2%}) | 最佳{k}天占累计收益 {top.sum()/total:.0%} | 日期: {list(top.index.strftime('%Y%m%d'))}"
    print(_msg); return _msg
spike_res = [spike_test(lsb['long'], 'Long(G10)'), spike_test(lsb['balance'], 'Balance多空')]

#  Cell 4: 策略函数定义与执行(改造版: 懒人账本向量化 | 报告与账本NAV口径随USE_COMPOUND)
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.stats.mstats import winsorize
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
factor_name_str = ' + '.join(ACTIVE_FACTORS)  # 因子名称字符串
def calc_metrics(daily_ret):  # 日收益率Series → 年化/波动/夏普/回撤(口径随USE_COMPOUND)
    n = len(daily_ret)
    if n == 0: return {'ann_ret': 0, 'ann_vol': 0, 'sharpe': 0, 'win_rate': 0, 'max_dd': 0, 'cum_ret': 0}
    ann_ret = ((1 + daily_ret).prod() ** (ANNUAL_DAYS / n) - 1) if USE_COMPOUND else daily_ret.sum() / n * ANNUAL_DAYS
    ann_vol = daily_ret.std() * np.sqrt(ANNUAL_DAYS) if n >= 2 else 0
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0; win_rate = (daily_ret > 0).mean() * 100
    nav = (1 + daily_ret).cumprod() if USE_COMPOUND else 1 + daily_ret.cumsum()  # NAV按口径重建, 回撤/累计由NAV派生
    max_dd = (nav - nav.cummax()).min(); cum_ret = nav.iloc[-1] - 1
    return {'ann_ret': ann_ret, 'ann_vol': ann_vol, 'sharpe': sharpe, 'win_rate': win_rate, 'max_dd': max_dd, 'cum_ret': cum_ret}
def draw_summary_table(ax, cell_text, col_labels, title):
    ax.axis('off')
    tbl = ax.table(cellText=cellText if False else cell_text, colLabels=col_labels, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 2)
    for j in range(len(col_labels)): tbl[0, j].set_facecolor('#c0392b'); tbl[0, j].set_text_props(color='white', fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
def lazy_strategy(factor, return_panel):  # 懒人策略(固定买高G10): 开仓等权top10%; 持有到rank>0.2(跌出G9)才卖; 卖出金额等权买新进top10%; 因子缺失日不调仓 | 条④: 标签访问→numpy行访问, 逐票累加→点积, 账本.loc切片→前缀和O(1), 仿真实测5.8x
    BUY_TH, SAFE_TH = 0.1, 0.2
    daily_ranks = factor.shift(EXEC_LAG).rank(axis=1, pct=True, ascending=False, method='first')  # 固定买高: 因子值最大→rank最小
    dates = factor.index.sort_values(); holdings = {}; cash_w = 0.0; first_i = None
    for i, d in enumerate(dates):
        r = daily_ranks.loc[d].dropna(); buy = r[r <= BUY_TH]
        if len(buy) == 0: continue
        w = 1.0 / len(buy); holdings = {stk: w for stk in buy.index}; cash_w = 0.0; first_i = i; break
    nav_series, holdings_count, daily_hold_sets, rebalance_dates = [], [], [], []
    if first_i is None:
        nav_df = pd.DataFrame(1.0, index=dates, columns=['nav'])
        return {'nav_df': nav_df, 'ret_series': nav_df['nav'].diff().fillna(0), 'rebalance_dates': [], 'holdings_count': [0]*len(dates), 'avg_hold_days': 0, 'n_trades': 0, 'ledger_stats': {}, 'ledger_df': pd.DataFrame()}
    _R = daily_ranks.reindex(dates).to_numpy(); _dcols = np.asarray(daily_ranks.columns)  # 秩矩阵按dates行序
    _rp0 = return_panel.fillna(0.0); _rv = _rp0.to_numpy(); _ridx = _rp0.index
    _d2p = {d: i for i, d in enumerate(_ridx)}; _c2p = {c: j for j, c in enumerate(_rp0.columns)}  # 日期/股票→行列号
    _cs = np.vstack([np.zeros((1, _rv.shape[1])), _rv.cumsum(axis=0)])  # 账本前缀和: _cs[k]=前k行和
    _sr = _ridx.searchsorted
    def _win_ret(stk, e_i, x_i):  # 旧seg=return_panel.loc[dates[e+1]:dates[x], stk].fillna(0).sum(), 标签切片边界O(1)化
        _j = _c2p.get(stk)
        if _j is None: return 0.0
        _p0 = int(_sr(dates[e_i], 'right')); _pe = int(_sr(dates[x_i], 'right'))  # 排他上下界: 窗口=(dates[e], dates[x]]
        return float(_cs[_pe, _j] - _cs[_p0, _j])
    _hs = list(holdings.keys()); _hw = np.array(list(holdings.values()), dtype=float)  # 持仓代码序表+权重向量(替代dict逐票循环, 插入序与旧dict一致)
    _hc = np.array([_c2p.get(s, -1) for s in _hs], dtype=int)  # 收益列位; -1=不在收益面板(旧get默认0.0同语义)
    cum_ret = 0.0
    for i, d in enumerate(dates):
        if i < first_i: nav_series.append(1.0); holdings_count.append(0); daily_hold_sets.append(set()); continue
        if i > first_i:
            _p = _d2p.get(d)
            if _hs:
                _m = _hc >= 0
                _rr = np.zeros(len(_hs)); _rr[_m] = _rv[_p, _hc[_m]] if _p is not None else 0.0
                _rr = np.where(np.isnan(_rr), 0.0, _rr)
                port_ret = float((_hw * _rr).sum())
            else: port_ret = 0.0; _rr = np.zeros(0)
            cum_ret = (1 + cum_ret) * (1 + port_ret) - 1 if USE_COMPOUND else cum_ret + port_ret; denom = 1.0 + port_ret  # 账本NAV口径随开关; 权重漂移机制不变
            if abs(denom) > 1e-12:
                _hw = _hw * (1.0 + _rr) / denom  # 权重漂移向量化(_rr已NaN→0, 与旧逐票get默认0同语义)
                cash_w = cash_w / denom if cash_w > 0 else cash_w
                _row = _R[i]; _vm = ~np.isnan(_row)
                if _vm.sum() >= 50:
                    _valid_cols = _dcols[_vm]; _vr = _row[_vm]
                    buy_zone = set(_valid_cols[_vr <= BUY_TH]); safe_zone = set(_valid_cols[_vr <= SAFE_TH])
                    _keep = [k for k, s in enumerate(_hs) if s in safe_zone]
                    to_sell = [s for k, s in enumerate(_hs) if s not in safe_zone]; remaining_keys = [_hs[k] for k in _keep]; new_buys = buy_zone - set(remaining_keys)
                    if remaining_keys or new_buys:
                        for stk in to_sell: cash_w += _hw[_hs.index(stk)]
                        _hs = [_hs[k] for k in _keep]; _hw = _hw[np.array(_keep, dtype=int)]; _hc = _hc[np.array(_keep, dtype=int)]
                        if new_buys and cash_w > 1e-15:
                            buy_w = cash_w / len(new_buys)
                            for stk in new_buys: _hs.append(stk); _hw = np.append(_hw, buy_w); _hc = np.append(_hc, _c2p.get(stk, -1))
                            cash_w = 0.0; rebalance_dates.append(d)
                        tot = _hw.sum() + cash_w
                        if tot > 1e-12:
                            _hw = _hw / tot; cash_w /= tot
        nav_series.append(1.0 + cum_ret); holdings_count.append(len(_hs)); daily_hold_sets.append(set(_hs))
    nav_df = pd.DataFrame(nav_series, index=dates, columns=['nav']); ret_series = nav_df['nav'].diff().fillna(0)
    entry_day = {}; hold_periods = []; trade_ledger = []
    for i, day_set in enumerate(daily_hold_sets):
        prev = daily_hold_sets[i-1] if i > 0 else set()
        for stk in day_set - prev: entry_day[stk] = i
        for stk in prev - day_set:
            if stk in entry_day:
                e = entry_day[stk]; hold_periods.append(i - e)
                trade_ledger.append({'ts_code': stk, 'entry_date': dates[e], 'exit_date': dates[i], 'days': i - e, 'ret': _win_ret(stk, e, i)}); del entry_day[stk]
    last_i = len(daily_hold_sets) - 1
    for stk, start in entry_day.items():  # 期末未平仓
        hold_periods.append(last_i - start)
        trade_ledger.append({'ts_code': stk, 'entry_date': dates[start], 'exit_date': None, 'days': last_i - start, 'ret': _win_ret(stk, start, last_i) if start < last_i else 0.0})  # 当日进场无持仓收益
    ledger_df = pd.DataFrame(trade_ledger)
    ledger_stats = {'n': len(ledger_df), 'mean': ledger_df['ret'].mean(), 'median': ledger_df['ret'].median(), 'win': (ledger_df['ret'] > 0).mean(), 'avg_days': ledger_df['days'].mean()} if len(ledger_df) else {}
    return {'nav_df': nav_df, 'ret_series': ret_series, 'rebalance_dates': rebalance_dates, 'holdings_count': holdings_count, 'avg_hold_days': np.mean(hold_periods) if hold_periods else 0, 'n_trades': len(hold_periods), 'ledger_stats': ledger_stats, 'ledger_df': ledger_df, 'daily_hold_sets': daily_hold_sets}
# ---- 执行懒人策略(只做多G10) ----
print("运行 G10 懒人策略 (固定买高)...")
g10_lazy = lazy_strategy(factor_lazy, return_panel); g10_lazy_nav = g10_lazy['ret_series']  # factor_lazy=全长fltr掩码版, 懒人结果与HOLD无关
g10_metrics = calc_metrics(g10_lazy_nav); g10_metrics.update(g10_lazy)
if g10_lazy['ledger_stats']: _ls = g10_lazy['ledger_stats']; print(f"懒人每笔账本(单笔ret=单利窗口和,不随口径): {_ls['n']}笔 | 单笔均值{_ls['mean']*100:.2f}% | 中位{_ls['median']*100:.2f}% | 胜率{_ls['win']*100:.1f}% | 平均持有{_ls['avg_days']:.1f}天")
hcnt = [c for c in g10_lazy['holdings_count'] if c > 0]; g10_lazy_stats = {'avg_holdings': np.mean(hcnt) if hcnt else 0, 'avg_hold_days': g10_lazy['avg_hold_days'], 'n_trades': g10_lazy['n_trades']}
print(f"  年化: {g10_metrics['ann_ret']*100:.2f}% | 夏普: {g10_metrics['sharpe']:.2f} | 回撤: {g10_metrics['max_dd']*100:.2f}% | {g10_lazy_stats['avg_holdings']:.0f}只 / {g10_lazy_stats['avg_hold_days']:.1f}天 / {g10_lazy_stats['n_trades']}笔平仓")
spike_res.append(spike_test(g10_lazy_nav, 'Lazy(G10)'))
# ---- 分组基准与年度表现 ----
group_metrics = {col: calc_metrics(group_df[col]) for col in group_df.columns}
yearly_pivot = (group_df.groupby(group_df.index.year).agg(lambda x: (1 + x).prod() - 1) if USE_COMPOUND else group_df.groupby(group_df.index.year).sum()) * 100  # 年度收益(%), 口径随开关
print("分组指标: " + ", ".join(f"{c}: 年化{group_metrics[c]['ann_ret']*100:.1f}%/Sharpe{group_metrics[c]['sharpe']:.2f}" for c in group_df.columns))

# Cell 5: 可视化 
ic_mean, ic_ir = stats['ic_mean'], stats['ic_ir']
# ---- 1. 标准主图: Long/Short/Balance + 统计框 ----
print("正在绘制 L/S/B 标准主图...")
fig, ax = plt.subplots(figsize=(14, 7))
lines = [('Long (G10, Estimator)', lsb['long'], 'royalblue', 'long'), ('Short (G1, Estimator)', lsb['short'], 'darkorange', 'short'), ('Balance (0.5x(L-S), Estimator)', lsb['balance'], 'green', 'balance')]
stats_lines = []
for label, ser, color, hkey in lines:
    r = ser.dropna(); nav = (1 + r).cumprod() if USE_COMPOUND else 1 + r.cumsum(); m = calc_metrics(r)
    ax.plot(nav.index, nav, label=label, color=color, linewidth=1.8)
    stats_lines.append(f"{label}: Ann {m['ann_ret']*100:.2f}% | Vol {m['ann_vol']*100:.2f}% | Sharpe {m['sharpe']:.2f}")
ax.text(0.02, 0.98, '\n'.join(stats_lines), transform=ax.transAxes, fontsize=10, va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='lightgray'))
ax.set_title(f"{factor_name_str} - Cumulative Returns: Long / Short / Balance (Group Estimator), HOLD={HOLD_PERIOD}", fontsize=14, fontweight='bold')
ax.set_ylabel('NAV (Compound)' if USE_COMPOUND else 'NAV (Simple Interest)'); ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{output_dir}/LSB_Strategy.png", dpi=150, bbox_inches='tight'); plt.show()

# ---- 3. 懒人策略净值对比图 (固定多头G10) ----
print("正在绘制懒人策略净值曲线...")
lazy_nav = g10_lazy['nav_df']
plt.figure(figsize=(14, 6))
plt.plot(lazy_nav.index, lazy_nav['nav'], label='G10 Lazy (Hold G10+G9)', color='red', linewidth=2)
bench_nav = (1 + group_df['G10']).cumprod() if USE_COMPOUND else 1 + group_df['G10'].cumsum()
common_idx = lazy_nav.index.intersection(bench_nav.index)
plt.plot(common_idx, bench_nav.loc[common_idx], label='G10 Estimator (Group Table)', color='blue', linewidth=1.5, linestyle='--', alpha=0.7)
plt.title(f'Lazy Strategy vs G10 Estimator', fontsize=14, fontweight='bold')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{output_dir}/Lazy_Strategy_Backtest.png", dpi=150, bbox_inches='tight'); plt.show()
# ---- 4. Table 1: Factor Summary (G10基准) ----
bench_m = group_metrics['G10']; bench_label = 'G10'
col_labels = ['Factor', 'Rank IC', 'Rank ICIR', 'Ann. Return', 'Ann. Vol', 'IR', 'Win Rate', 'Max DD']
cell_text = [[factor_name_str, f'{ic_mean*100:.2f}%', f'{ic_ir:.2f}', f'{bench_m["ann_ret"]*100:.2f}%', f'{bench_m["ann_vol"]*100:.2f}%' if np.isfinite(bench_m["ann_vol"]) else 'N/A', f'{bench_m["sharpe"]:.2f}' if np.isfinite(bench_m["sharpe"]) else 'N/A', f'{bench_m["win_rate"]:.2f}%', f'{bench_m["max_dd"]*100:.2f}%']]
fig, ax = plt.subplots(figsize=(13, 1.5)); ax.axis('off')
tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 2)
for j in range(len(col_labels)): tbl[0, j].set_facecolor('#c0392b'); tbl[0, j].set_text_props(color='white', fontweight='bold')
ax.set_title(f"Factor Performance Summary ({bench_label}), HOLD={HOLD_PERIOD}", fontsize=14, fontweight='bold', pad=10)
plt.tight_layout(); plt.savefig(f"{output_dir}/Factor_Summary.png", dpi=150, bbox_inches='tight'); plt.show()
# ---- 5. Table 2: Group Performance ----
col_labels2 = ['Group', 'Cum Ret', 'Ann Ret', 'Ann Vol', 'IR', 'Win Rate', 'Max DD']
cell_text2 = [[col, f'{group_metrics[col]["cum_ret"]*100:.2f}%', f'{group_metrics[col]["ann_ret"]*100:.2f}%', f'{group_metrics[col]["ann_vol"]*100:.2f}%', f'{group_metrics[col]["sharpe"]:.2f}', f'{group_metrics[col]["win_rate"]:.2f}%', f'{group_metrics[col]["max_dd"]*100:.2f}%'] for col in group_df.columns]
fig2, ax2 = plt.subplots(figsize=(13, 5)); ax2.axis('off')
tbl2 = ax2.table(cellText=cell_text2, colLabels=col_labels2, loc='center', cellLoc='center')
tbl2.auto_set_font_size(False); tbl2.set_fontsize(10); tbl2.scale(1, 2.0)
for j in range(len(col_labels2)): tbl2[0, j].set_facecolor('#c0392b'); tbl2[0, j].set_text_props(color='white', fontweight='bold')
ax2.set_title(f"Group Performance Summary, HOLD={HOLD_PERIOD}", fontsize=14, fontweight='bold', pad=10)
plt.tight_layout(); plt.savefig(f"{output_dir}/Group_Performance.png", dpi=150, bbox_inches='tight'); plt.show()
# ---- 6. Table 3: Yearly Performance ----
col_labels3 = list(yearly_pivot.columns)
cell_text3 = [[f'{yearly_pivot.iloc[i, j]:.2f}' for j in range(len(col_labels3))] for i in range(len(yearly_pivot))]
row_labels3 = [str(y) for y in yearly_pivot.index]
fig3, ax3 = plt.subplots(figsize=(14, 2 + len(yearly_pivot) * 0.5)); ax3.axis('off')
tbl3 = ax3.table(cellText=cell_text3, colLabels=col_labels3, rowLabels=row_labels3, loc='center', cellLoc='center')
tbl3.auto_set_font_size(False); tbl3.set_fontsize(10); tbl3.scale(1, 1.8)
for j in range(len(col_labels3)): tbl3[0, j].set_facecolor('#c0392b'); tbl3[0, j].set_text_props(color='white', fontweight='bold')
for i in range(len(row_labels3)): tbl3[i+1, -1].set_facecolor('#f0f0f0'); tbl3[i+1, -1].set_text_props(fontweight='bold')
ax3.set_title(f'Yearly Performance (%), HOLD={HOLD_PERIOD}', fontsize=14, fontweight='bold', pad=10)
plt.tight_layout(); plt.savefig(f"{output_dir}/Yearly_Performance.png", dpi=150, bbox_inches='tight'); plt.show()
# ---- 7. Table 4: Lazy Strategy Summary ----
col_labels4 = ['Strategy', 'Ann. Return', 'Ann. Vol', 'IR', 'Win Rate', 'Max DD', 'Avg Holdings', 'Avg Hold Days']
cell_text4 = [[factor_name_str, f'{g10_metrics["ann_ret"]*100:.2f}%', f'{g10_metrics["ann_vol"]*100:.2f}%', f'{g10_metrics["sharpe"]:.2f}', f'{g10_metrics["win_rate"]:.2f}%', f'{g10_metrics["max_dd"]*100:.2f}%', f'{g10_lazy_stats["avg_holdings"]:.1f}', f'{g10_lazy_stats["avg_hold_days"]:.1f}']]
fig4, ax4 = plt.subplots(figsize=(13, 1.5)); ax4.axis('off')
tbl4 = ax4.table(cellText=cell_text4, colLabels=col_labels4, loc='center', cellLoc='center')
tbl4.auto_set_font_size(False); tbl4.set_fontsize(11); tbl4.scale(1, 2)
for j in range(len(col_labels4)): tbl4[0, j].set_facecolor('#c0392b'); tbl4[0, j].set_text_props(color='white', fontweight='bold')
ax4.set_title(f"Lazy Strategy Summary", fontsize=14, fontweight='bold', pad=10)
plt.tight_layout(); plt.savefig(f"{output_dir}/Lazy_Strategy_Summary.png", dpi=150, bbox_inches='tight'); plt.show()
# ---- 8. 100组散点 2x2 (持有期 2/5/10/20) ----
print("开始生成 100 组多持有期散点图 (2/5/10/20天)...")
group_id = np.ceil(factor.rank(axis=1, pct=True, method='first') * 100)  
ret_cum = return_panel.cumsum()
def _group_mean_ret(gid_mat, ret_mat, mp_dates):  
    _g = gid_mat.reindex(index=mp_dates); _r = ret_mat.reindex(index=mp_dates)
    _gm = _g.to_numpy(); _rm = _r.to_numpy(); _pair = ~np.isnan(_gm) & ~np.isnan(_rm)
    _gf = _gm[_pair].astype(np.int64); _rf = np.where(np.isnan(_rm), 0.0, _rm)[_pair]
    _sum = np.bincount(_gf, weights=_rf, minlength=101); _cnt = np.bincount(_gf, minlength=101)
    return pd.Series(np.where(_cnt > 0, _sum / np.maximum(_cnt, 1), np.nan)[1:101], index=range(1, 101)).dropna()
def plot_scatter(ax, group_mean_ret, days):
    slope, intercept, r_value, p_value, std_err = linregress(group_mean_ret.index, group_mean_ret.values)
    r_squared = r_value ** 2; t_value = slope / std_err; x_norm = (group_mean_ret.index - 1) / (100 - 1)
    slope_norm, intercept_norm, _, _, _ = linregress(x_norm, group_mean_ret.values); y_fit_norm = intercept_norm + slope_norm * x_norm
    ax.scatter(x_norm, group_mean_ret.values * 10000, s=60, c='royalblue', alpha=0.8, edgecolor='navy')
    ax.plot(x_norm, y_fit_norm * 10000, color='#e74c3c', linewidth=2, linestyle='--')
    ax.text(0.98, 0.02, f'R² = {r_squared:.3f}\nSlope = {slope_norm*10000:.2f} BP/unit\nT = {abs(t_value):.3f}', transform=ax.transAxes, ha='right', va='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    ax.set_title(f'{days} Days Holding', fontsize=12, fontweight='bold'); ax.set_xlabel('Factor Group (Normalized 0-1)'); ax.set_ylabel('Average Return (BP)'); ax.grid(True, alpha=0.3)
fig, axes = plt.subplots(2, 2, figsize=(14, 12)); configs = [(h, EXEC_LAG + 1, EXEC_LAG + h) for h in (2, 5, 10, 20)]
for ax, (days, start_shift, end_shift) in zip(axes.flat, configs):
    period_ret_sum = ret_cum.shift(-end_shift) - ret_cum.shift(-(start_shift - 1)); fwd_ret_mp = period_ret_sum / days
    mp_dates = group_id.index.intersection(fwd_ret_mp.index)
    group_mean_ret = _group_mean_ret(group_id, fwd_ret_mp, mp_dates)
    if group_mean_ret.empty: ax.axis('off'); continue
    plot_scatter(ax, group_mean_ret, days)
plt.tight_layout(); plt.savefig(f"{output_dir}/Multi_Period_Scatter_2x2.png", dpi=150, bbox_inches='tight'); plt.show()
print(f"✅ 所有图表已保存至: {output_dir}")

# Cell 5.5: 最近1200交易日 —— 全部图表的_1200d版本(近端口径) | Daily_Rank_IC已删
_N5 = min(1200, len(group_df)); _idx = group_df.index[-_N5:]
_g5 = group_df.loc[_idx]; _f5 = factor.loc[_idx]
ic5 = ic_series.reindex(_idx).dropna()
lz5 = g10_lazy_nav.reindex(_idx).dropna()
print(f"--- Cell 5.5: last {_N5} sessions {_idx[0]:%Y%m%d}~{_idx[-1]:%Y%m%d} ---")

# ① LSB 主图 (1200)
fig, ax = plt.subplots(figsize=(14, 7))
_stats = []
for label, ser, color in [('Long (G10, Estimator)', _g5['G10'], 'royalblue'), ('Short (G1, Estimator)', _g5['G1'], 'darkorange'), ('Balance (0.5x(L-S), Estimator)', 0.5*(_g5['G10']-_g5['G1']), 'green')]:
    r = ser.dropna(); nav = (1 + r).cumprod() if USE_COMPOUND else 1 + r.cumsum(); m = calc_metrics(r)
    ax.plot(nav.index, nav, label=label, color=color, linewidth=1.8)
    _stats.append(f"{label}: Ann {m['ann_ret']*100:.2f}% | Vol {m['ann_vol']*100:.2f}% | Sharpe {m['sharpe']:.2f}")
ax.text(0.02, 0.98, '\n'.join(_stats), transform=ax.transAxes, fontsize=10, va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='lightgray'))
ax.set_title(f"{factor_name_str} - L/S/B (last {_N5} sessions), HOLD={HOLD_PERIOD}", fontsize=14, fontweight='bold')
ax.set_ylabel('NAV'); ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{output_dir}/LSB_Strategy_1200d.png", dpi=150, bbox_inches='tight'); plt.show()

# ② Lazy vs G10 Estimator (1200)
_nav5 = 1 + lz5.cumsum()          # 单利NAV(USE_COMPOUND=True时改(1+lz5).cumprod())
_bench5 = 1 + _g5['G10'].cumsum()
plt.figure(figsize=(14, 6))
plt.plot(_nav5.index, _nav5, label='G10 Lazy (Hold G10+G9)', color='red', linewidth=2)
_c = _nav5.index.intersection(_bench5.index)
plt.plot(_c, _bench5.loc[_c], label='G10 Estimator (Group Table)', color='blue', linewidth=1.5, linestyle='--', alpha=0.7)
plt.title(f'Lazy Strategy vs G10 Estimator (last {_N5} sessions)', fontsize=14, fontweight='bold')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{output_dir}/Lazy_Strategy_Backtest_1200d.png", dpi=150, bbox_inches='tight'); plt.show()


# ③ Factor Summary 表 (1200: RankIC/ICIR用切片ic, G10基准用切片分组)
ic5m, ic5ir = ic5.mean(), ic5.std()
ic5ir = ic5m / ic5ir if ic5ir != 0 else 0
bench_m = calc_metrics(_g5['G10'])
col_labels = ['Factor', 'Rank IC', 'Rank ICIR', 'Ann. Return', 'Ann. Vol', 'IR', 'Win Rate', 'Max DD']
cell_text = [[factor_name_str, f'{ic5m*100:.2f}%', f'{ic5ir:.2f}', f'{bench_m["ann_ret"]*100:.2f}%', f'{bench_m["ann_vol"]*100:.2f}%', f'{bench_m["sharpe"]:.2f}', f'{bench_m["win_rate"]:.2f}%', f'{bench_m["max_dd"]*100:.2f}%']]
fig, ax = plt.subplots(figsize=(13, 1.5)); ax.axis('off')
tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 2)
for j in range(len(col_labels)): tbl[0, j].set_facecolor('#c0392b'); tbl[0, j].set_text_props(color='white', fontweight='bold')
ax.set_title(f"Factor Performance Summary (last {_N5} sessions)", fontsize=14, fontweight='bold', pad=10)
plt.tight_layout(); plt.savefig(f"{output_dir}/Factor_Summary_1200d.png", dpi=150, bbox_inches='tight'); plt.show()

# ④ Group Performance 表 (1200)
gm5 = {c: calc_metrics(_g5[c]) for c in _g5.columns}
cl2 = ['Group', 'Cum Ret', 'Ann Ret', 'Ann Vol', 'IR', 'Win Rate', 'Max DD']
ct2 = [[c, f'{gm5[c]["cum_ret"]*100:.2f}%', f'{gm5[c]["ann_ret"]*100:.2f}%', f'{gm5[c]["ann_vol"]*100:.2f}%', f'{gm5[c]["sharpe"]:.2f}', f'{gm5[c]["win_rate"]:.2f}%', f'{gm5[c]["max_dd"]*100:.2f}%'] for c in _g5.columns]
fig, ax = plt.subplots(figsize=(13, 5)); ax.axis('off')
t2 = ax.table(cellText=ct2, colLabels=cl2, loc='center', cellLoc='center')
t2.auto_set_font_size(False); t2.set_fontsize(10); t2.scale(1, 2)
for j in range(len(cl2)): t2[0, j].set_facecolor('#c0392b'); t2[0, j].set_text_props(color='white', fontweight='bold')
ax.set_title(f"Group Performance (last {_N5} sessions), HOLD={HOLD_PERIOD}", fontsize=14, fontweight='bold', pad=10)
plt.tight_layout(); plt.savefig(f"{output_dir}/Group_Performance_1200d.png", dpi=150, bbox_inches='tight'); plt.show()

# ⑤ Lazy Summary 表 (1200)
_hc_s = pd.Series(g10_lazy['holdings_count'], index=g10_lazy['nav_df'].index).reindex(_idx)
_hc = [c for c in _hc_s.dropna().tolist() if c > 0]; _avg_h = float(np.mean(_hc)) if _hc else 0.0
_led = g10_lazy.get('ledger_df', pd.DataFrame())
if len(_led):
    _sub = _led[(_led['entry_date'] >= _idx[0]) & (_led['entry_date'] <= _idx[-1])]
    _avg_d = float(_sub['days'].mean()) if len(_sub) else 0.0
else: _avg_d = 0.0
lz5m = calc_metrics(lz5)
cl4 = ['Strategy', 'Ann. Return', 'Ann. Vol', 'IR', 'Win Rate', 'Max DD', 'Avg Holdings', 'Avg Hold Days']
ct4 = [[f'G10 Lazy {_N5}d', f'{lz5m["ann_ret"]*100:.2f}%', f'{lz5m["ann_vol"]*100:.2f}%', f'{lz5m["sharpe"]:.2f}', f'{lz5m["win_rate"]:.2f}%', f'{lz5m["max_dd"]*100:.2f}%', f'{_avg_h:.1f}', f'{_avg_d:.1f}']]
fig, ax = plt.subplots(figsize=(13, 1.5)); ax.axis('off')
t4 = ax.table(cellText=ct4, colLabels=cl4, loc='center', cellLoc='center')
t4.auto_set_font_size(False); t4.set_fontsize(11); t4.scale(1, 2)
for j in range(len(cl4)): t4[0, j].set_facecolor('#c0392b'); t4[0, j].set_text_props(color='white', fontweight='bold')
ax.set_title(f"Lazy Strategy Summary (last {_N5} sessions)", fontsize=14, fontweight='bold', pad=10)
plt.tight_layout(); plt.savefig(f"{output_dir}/Lazy_Strategy_Summary_1200d.png", dpi=150, bbox_inches='tight'); plt.show()

# ⑥ Yearly Performance (1200内按年)
y5 = _g5.groupby(_g5.index.year).sum() * 100 if not USE_COMPOUND else _g5.groupby(_g5.index.year).agg(lambda x: (1+x).prod()-1) * 100
cl3 = list(y5.columns); ct3 = [[f'{y5.iloc[i, j]:.2f}' for j in range(len(cl3))] for i in range(len(y5))]
rl3 = [str(y) for y in y5.index]
fig, ax = plt.subplots(figsize=(14, 2 + len(y5) * 0.5)); ax.axis('off')
t3 = ax.table(cellText=ct3, colLabels=cl3, rowLabels=rl3, loc='center', cellLoc='center')
t3.auto_set_font_size(False); t3.set_fontsize(10); t3.scale(1, 1.8)
for j in range(len(cl3)): t3[0, j].set_facecolor('#c0392b'); t3[0, j].set_text_props(color='white', fontweight='bold')
ax.set_title(f'Yearly Performance (last {_N5} sessions, %)', fontsize=14, fontweight='bold', pad=10)
plt.tight_layout(); plt.savefig(f"{output_dir}/Yearly_Performance_1200d.png", dpi=150, bbox_inches='tight'); plt.show()

# ⑦ Multi_Period 散点 2x2 (1200: 因子分组用切片, 未来持有期照旧向未来取)
print("生成 1200d 多持有期散点图 (2/5/10/20天)...")
gid5 = np.ceil(_f5.rank(axis=1, pct=True, method='first') * 100)
ret_cum = return_panel.cumsum()
def _group_mean_ret(gid_mat, ret_mat, mp_dates):
    _g = gid_mat.reindex(index=mp_dates); _r = ret_mat.reindex(index=mp_dates)
    _gm = _g.to_numpy(); _rm = _r.to_numpy(); _pair = ~np.isnan(_gm) & ~np.isnan(_rm)
    _gf = _gm[_pair].astype(np.int64); _rf = np.where(np.isnan(_rm), 0.0, _rm)[_pair]
    _sum = np.bincount(_gf, weights=_rf, minlength=101); _cnt = np.bincount(_gf, minlength=101)
    return pd.Series(np.where(_cnt > 0, _sum / np.maximum(_cnt, 1), np.nan)[1:101], index=range(1, 101)).dropna()
def plot_scatter(ax, group_mean_ret, days):
    slope, intercept, r_value, p_value, std_err = linregress(group_mean_ret.index, group_mean_ret.values)
    r_squared = r_value ** 2; t_value = slope / std_err; x_norm = (group_mean_ret.index - 1) / (100 - 1)
    slope_norm, intercept_norm, _, _, _ = linregress(x_norm, group_mean_ret.values); y_fit = intercept_norm + slope_norm * x_norm
    ax.scatter(x_norm, group_mean_ret.values * 10000, s=60, c='royalblue', alpha=0.8, edgecolor='navy')
    ax.plot(x_norm, y_fit * 10000, color='#e74c3c', linewidth=2, linestyle='--')
    ax.text(0.98, 0.02, f'R² = {r_squared:.3f}\nSlope = {slope_norm*10000:.2f} BP/unit\nT = {abs(t_value):.3f}', transform=ax.transAxes, ha='right', va='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    ax.set_title(f'{days} Days Holding', fontsize=12, fontweight='bold'); ax.set_xlabel('Factor Group (Normalized 0-1)'); ax.set_ylabel('Average Return (BP)'); ax.grid(True, alpha=0.3)
fig, axes = plt.subplots(2, 2, figsize=(14, 12)); configs = [(h, EXEC_LAG + 1, EXEC_LAG + h) for h in (2, 5, 10, 20)]
for ax, (days, sft0, sft1) in zip(axes.flat, configs):
    prs = ret_cum.shift(-sft1) - ret_cum.shift(-(sft0 - 1)); fwd = prs / days
    mp_dates = gid5.index.intersection(fwd.index)
    gmr = _group_mean_ret(gid5, fwd, mp_dates)
    if gmr.empty: ax.axis('off'); continue
    plot_scatter(ax, gmr, days)
plt.tight_layout(); plt.savefig(f"{output_dir}/Multi_Period_Scatter_2x2_1200d.png", dpi=150, bbox_inches='tight'); plt.show()
print(f"✅ 1200d 图表全齐: LSB/Lazy对比/FactorSummary/GroupPerf/LazySummary/Yearly/散点 -> {output_dir}")

#  Cell 6: CSV 导出(参数区迁Cell3+建目录闭环+正交性三段落盘) 
import re
csv_path = f"{output_dir}/results.csv"  # output_dir已在Cell0最前建好
_skip = {'output_dir'}  # 单因子模式: 原多因子/TORCH/LGBM过滤键已无对应参数
_fw = {}  # FIXED_WEIGHTS已随计算层删除, Cell6原兜底结构保留
_items = [(('FIXED_WEIGHTS(非0)', _fw) if k == 'FIXED_WEIGHTS' else (k, v)) for k, v in PARAMS_TO_EXPORT.items() if k not in _skip and k != 'FIXED_WEIGHTS']
_fp = [f"{k}={v}" for k, v in _items if re.match(r'FACTOR\d+_(WINDOW|N)$', str(k))]
_rest = [(k, v) for k, v in _items if not re.match(r'FACTOR\d+_(WINDOW|N)$', str(k))]
with open(csv_path, 'w', encoding='utf-8-sig') as f:
    f.write("参数设置\n")
    if _fp: f.write("因子参数: " + ", ".join(_fp) + "\n")
    for i in range(0, len(_rest), 3): f.write(", ".join(f"{k}: {v}" for k, v in _rest[i:i+3]) + "\n")
    f.write("IC统计\n")
    f.write(f"Factor: {factor_name_str} | Period: {START_DATE} ~ {END_DATE} | Days: {len(group_df)} | 口径: {'复利' if USE_COMPOUND else '单利'} | Rank IC: {ic_mean*100:.2f}% | Rank ICIR: {ic_ir:.2f} | Win Rate: {stats['win_rate']:.1f}%\n")
    for f_name in ACTIVE_FACTORS:
        if f_name in aligned_panels:
            _st = factor_stat(aligned_panels[f_name].loc[factor_eval.index, factor_eval.columns], forward_ret_eval)
            f.write(f"{f_name}: Rank IC {_st['ic_mean']*100:.2f}%, ICIR {_st['ic_ir']:.2f}, Win {_st['win_rate']:.1f}%\n")
    f.write("去尖刺测试\n" + "\n".join(spike_res) + "\n")
    f.write("LSB Estimator (Group Table Derived)\nStrategy,Ann Ret%,Ann Vol%,Sharpe,Max DD%\n")
    for key, cname in [('long', 'Long(G10)'), ('short', 'Short(G1)'), ('balance', 'Balance')]:
        _m = calc_metrics(lsb[key]); f.write(f"{cname},{_m['ann_ret']*100:.2f},{_m['ann_vol']*100:.2f},{_m['sharpe']:.2f},{_m['max_dd']*100:.2f}\n")
    f.write("10-Group Performance\nGroup,Ann Ret%,Ann Vol%,Sharpe,Win Rate%,Max DD%\n")
    for col in group_df.columns:
        m = group_metrics[col]; f.write(f"{col},{m['ann_ret']*100:.2f},{m['ann_vol']*100:.2f},{m['sharpe']:.2f},{m['win_rate']:.2f},{m['max_dd']*100:.2f}\n")
    f.write(f"Yearly Performance (%), {'compound' if USE_COMPOUND else 'simple'}\nYear," + ",".join(yearly_pivot.columns) + "\n")
    for y in yearly_pivot.index: f.write(f"{y}," + ",".join(f"{yearly_pivot.loc[y, c]:.2f}" for c in yearly_pivot.columns) + "\n")
    f.write("Lazy Strategy (G10, 固定买高)\nStrategy,Ann Ret%,Ann Vol%,Sharpe,Win Rate%,Max DD%,Avg Holdings,Avg Hold Days\n")
    f.write(f"G10 Lazy,{g10_metrics['ann_ret']*100:.2f},{g10_metrics['ann_vol']*100:.2f},{g10_metrics['sharpe']:.2f},{g10_metrics['win_rate']:.2f},{g10_metrics['max_dd']*100:.2f},{g10_lazy_stats['avg_holdings']:.1f},{g10_lazy_stats['avg_hold_days']:.1f}\n")
    f.write("全时间回归显著性检验\n")
    for f_name in ACTIVE_FACTORS:
        if f_name in reg and reg[f_name] is not None:
            s = reg[f_name]; f.write(f"【{f_name}】均值 {s['beta_mean']*100:.4f}% | 胜率 {s['beta_win_rate']*100:.1f}% | |t|均值 {s['t_abs_mean']:.2f} | |t|>2占比 {s['t_abs_gt2_ratio']*100:.1f}% | |t|≥3占比 {s['t_abs_gt3_ratio']*100:.1f}%\n")
        else: f.write(f"【{f_name}】无有效数据\n")
    if reg_stats is not None:
        s = reg_stats; f.write(f"【复合因子】均值 {s['beta_mean']*100:.4f}% | 胜率 {s['beta_win_rate']*100:.1f}% | |t|均值 {s['t_abs_mean']:.2f} | |t|>2占比 {s['t_abs_gt2_ratio']*100:.1f}% | |t|≥3占比 {s['t_abs_gt3_ratio']*100:.1f}%\n")
print(f"Results saved to: {csv_path}")
# ---- 因子def公式写入results.csv(从批产ipynb检索def源码) ----
DEF_SOURCE_FILES = [
    './factor_batch.ipynb',   # 批产ipynb(def区在中间段)
]
import re, json
def _get_def_src(fname):
    pat = re.compile(rf'(def calc_factor{FACTOR_N}\(.*?)(?=\ndef calc_factor|\Z)', re.S)
    for _sf in DEF_SOURCE_FILES:
        try:
            if _sf.endswith('.ipynb'):
                _cells = [''.join(c['source']) for c in json.load(open(_sf))['cells']]
                for _c in _cells:
                    _m = pat.search(_c)
                    if _m: return _m.group(1).rstrip()
            else:
                _m = pat.search(open(_sf, encoding='utf-8').read())
                if _m: return _m.group(1).rstrip()
        except Exception: continue
    return "(源文件中未检索到, 请核对DEF_SOURCE_FILES)"
with open(csv_path, 'a', encoding='utf-8-sig') as f:
    f.write(f"\n因子def公式(FACTOR_N={FACTOR_N}, SIGN={FACTOR_SIGN}, SHAPE={FACTOR_SHAPE})\n")
    f.write(_get_def_src(FACTOR_N) + "\n")
print("def公式已附到results.csv")
print(f"✅ 所有文件已保存至: {output_dir}")
# 注：部分内容可能由AI生成
