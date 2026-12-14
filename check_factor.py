# 单因子feather快速检查: 行数/天数/日均票数/首尾样例
FACTOR_N = 70  # ← 只改这里
DATE_FROM, DATE_TO = '20010601', '20920801'  # 检查区间(含端点); 想看全历史就填 '20000101','20991231'
import pandas as pd
df = pd.read_feather(f'./factor_store_batch/factor{FACTOR_N}.feather')
df['trade_date'] = pd.to_datetime(df['trade_date'])
seg = df[(df['trade_date'] >= DATE_FROM) & (df['trade_date'] <= DATE_TO)]
print(f"factor{FACTOR_N} 全表: {len(df)} rows | 检查区间 {DATE_FROM}~{DATE_TO}: {len(seg)} rows")
if len(seg) == 0:
    print("⚠️ 区间内0行 = 批产洞(该段因子全NaN未落盘)")
else:
    _d = seg.groupby('trade_date')['ts_code'].nunique()
    print(f"有产出的交易日: {_d.shape[0]}天 | 日均票数: {_d.mean():.0f} | 单日最少: {_d.min()}({_d.idxmin():%Y%m%d})")
    print(seg.head(5).to_string()); print(seg.tail(5).to_string())
    #print(seg['trade_date'].dt.to_period('M').value_counts().sort_index().to_string())
# 注：部分内容可能由AI生成
