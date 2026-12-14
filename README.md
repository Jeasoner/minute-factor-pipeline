# minute-factor-pipeline

分钟级因子研究流水线：**批产 → 因子值库 → 粗筛 → 回测 → 库存体检** 的五件套工具链。

因子值以逐日宽表分钟数据为原料，产出长表 feather 因子值库；粗筛遍历全库出账本，单因子回测出全套诊断图，库存体检盯覆盖率与行密度。从造数到出图全链路本地可跑，自带假数据自测脚本。

## 文件清单

| 文件 | 功能 |
|---|---|
| `factor_batch.py` | 夜间批产：逐日加载分钟宽表 → 运行因子 def 区 → 因子值长表 feather 落盘 |
| `factor_backtest.py` | 单因子回测：IC / 十分组 / L·S·B 多空 / 懒人策略 / 多持有期散点，全套图+results.csv |
| `factor_sift.py` | 全量粗筛：遍历因子值库逐个算分组收益与 ICIR，输出滚动账本 |
| `inventory_check.py` | 库存体检：全部因子文件的日期覆盖率 / 相对行密度 / 缺文件清单 |
| `check_factor.py` | 单因子快查：行数 / 天数 / 日均票数 / 首尾样例 |
| `make_fake.py` | 假数据生成器：一键造全套分钟+日频+因子长表，五件套全链路自测（见下文） |

## 目录约定

```
workdir/
├── factor_batch.py / factor_backtest.py / factor_sift.py
├── inventory_check.py / check_factor.py
├── data/
│   ├── bar1min/                        # 分钟宽表: {字段}/{YYYYMMDD}.feather
│   │   ├── totalvolumetrade/           # 累计量(batch内自动转每分钟净量)
│   │   ├── totalvaluetrade/            # 累计成交额
│   │   ├── numtrades/                  # 累计成交笔数
│   │   ├── lastpx/ openpx/ highpx/ lowpx/ preclosepx/ midprice/
│   │   ├── bidprice0..9/ offerprice0..9/       # 十档价
│   │   ├── bidorderqty0..9/ offerorderqty0..9/ # 十档量
│   │   ├── bidnumorders0/ offernumorders0/ totalbidqty/ totalofferqty/
│   │   ├── weightedavgbidpx/ weightedavgofferpx/
│   │   └── orderqty_b0/ orderqty_s0/           # 逐笔委托(object串 'a|b|c')
│   └── daily_pool_99999999.feather  # 日频快照(最新池), 19列
├── factor_store_batch/                 # 因子值库(自动创建)
│   ├── daily_pool_{最新日}.feather  # 快照自动管理
│   └── factor{N}.feather               # 长表: trade_date / ts_code / factorN
└── output/{年月}/{日}/{时间戳}_factor{N}/  # 回测产出(图+results.csv)
```

分钟宽表 = `datetime` 列 + 每票一列的 float 矩阵；日频快照 19 列：
`trade_date, ts_code, ret1, amount, volume, const, active, op, hp, lp, dvd_multi, close_adj, ret, ret_raw, ret_cmp, beta, turn, tcap, mcap`。

## 快速开始

```bash
# 0) 假数据自测(可选): 一键造数, 验证五件套全链路
python make_fake.py && python factor_batch.py

# 1) 批产: 先试跑 22 个交易日验 def 报错与数据需求
#    factor_batch.py 内 TRY_DAYS = 22 → 通了改 None 正式跑
nohup python factor_batch.py > batch.log 2>&1 &

# 2) 单因子回测: 改 FACTOR_N / FACTOR_SIGN(-1=反向) / FACTOR_SHAPE(raw/invU/U)
python factor_backtest.py

# 3) 单因子快查
python check_factor.py

# 4) 全量粗筛 → 账本
python factor_sift.py

# 5) 库存体检
python inventory_check.py
```

## 写因子 def

在 `factor_batch.py` 的 def 区放 `calc_factorN(vol_pack, px_pack, universe, **kwargs)`，函数名自动注册、落盘名 `factorN` 自动跟，任意批次零改动换批。

**形参契约**（拼错会走 `**kwargs` → 静默全 NaN，务必逐字用契约名）：

```
vol_pack / px_pack / universe          # 基础三件
amt_pack / ntr_pack                    # 每分钟成交额 / 笔数
snap_pack / midprice_pack / wavg_pack  # 快照打包 / 中间价 / 加权均价
bid_packs / offer_packs                # 十档量
bidpx_packs / offerpx_packs            # 十档价
tb_pack / no_pack / of_pack            # 总挂单 / 委托笔数 / 逐笔委托串
```

多参数变体批量注册：`PARAM_GRID = {'factor7': {'q': [0.6, 0.75], 'win': [10, 20]}}` → 自动展开 4 个变体各自落盘。

## 机制说明

- **断点续跑**：重启自动跳过已拥有日期（按因子文件实有日期取并集，短日期集因子不拖回起点），全部完成则直接退出
- **flush 合并写**：每 N 天读旧 feather 合并去重后覆盖写，文件单调增长；中途死最多丢 N 天，边批产边回测随时可读
- **日频快照自愈**：分钟最新日落后于快照日时自动从 `99999999` 占位快照复制更新，目录永远只留最新一份；存储目录被删也能从零自愈
- **逐笔委托串**：`orderqty_b0/s0` 的 cell 为 `'a|b|c'` object 串，def 内自行 `sum(map(float, cell.split('|')))` 解析，空 cell 按 0
- **粗筛账本**：`ROLL_WINDOW=1/3/5/10` 对应独立账本 `factor_roll{N}.csv`，同 ROLL 重跑只补缺/过期因子

## 依赖

```
python >= 3.8
numpy  pandas  polars  pyarrow  scipy  matplotlib  joblib  tqdm
```

