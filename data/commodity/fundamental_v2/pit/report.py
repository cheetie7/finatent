from pathlib import Path
import hashlib
import pandas as pd
from selection import KEYS,select_asof
P=Path(__file__).parent
V=P.parent
R=V.parent
D=pd.read_parquet(V/'fundamental_v2_pit_fields.parquet')
BASE=pd.read_parquet(V/'fundamental_v2_raw_fields.parquet')
POOL=pd.read_parquet(R/'stock_pool.parquet')
grid=pd.DataFrame([(t,p.end_time.normalize(),p.year,{1:'Q1',2:'H1',3:'Q3',4:'FY'}[p.quarter],f)
 for t,listed in zip(POOL.ticker,POOL.list_date) for p in pd.period_range('2018Q4','2025Q3',freq='Q')
 if p.end_time.normalize()>=pd.Timestamp(listed) for f in sorted(BASE.field.unique())],
 columns=KEYS[:2]+['year','kind','field'])
assert len(grid[grid.year>=2020])==13257
latest=grid.merge(select_asof(D,'2025-12-31')[KEYS+['value','verification_status']],on=KEYS,how='left',validate='one_to_one')
startgrid=grid[grid.report_period.lt('2019-12-31')].merge(select_asof(D,'2020-01-02')[KEYS+['value']],on=KEYS,how='left')
firsts=D.sort_values('announcement_date').drop_duplicates(KEYS)
multi=D.groupby(KEYS).size()
first_unverified=firsts.merge(multi[multi.gt(1)].reset_index()[KEYS],on=KEYS)
first_unverified=first_unverified[first_unverified.value.isna()]
known=D.drop_duplicates(['ticker','report_period','version_id'])
source=D[D.source_sha256.notna()][['source_path','source_sha256']].drop_duplicates()
for x in source.itertuples():
    assert hashlib.sha256(Path(x.source_path).read_bytes()).hexdigest()==x.source_sha256
assert not D.duplicated(KEYS+['announcement_date']).any()
assert D.value.notna().equals(D.verification_status.eq('verified'))
assert (D.available_from.dropna()>D.loc[D.available_from.notna(),'announcement_date']).all()
assert D.available_from.notna().all()
L=[]
def add(s):L.append(s)
def table(headers,rows):
    add('| '+' | '.join(headers)+' |\n|'+'---|'*len(headers)+'\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows))
def pct(a,b):return f'{a:,}/{b:,} ({a/b:.2%})' if b else '—'
normal=latest[latest.year>=2020]
warm=latest[latest.year<2020]
missing=warm[warm.value.isna()].copy()
missing['reason']=missing.verification_status.fillna('missing_official_index_or_document')
missing.to_csv(P/'warmup_missing_fields.csv',index=False)
add(f"""# Fundamental V2 PIT 原始财务数据

截至 2025-12-31。历史版本表含 {len(D):,} 个字段版本事件，其中 {D.value.notna().sum():,} 个具有原件核验值。以研究期末查询，2020—2025 适用原始字段覆盖 {pct(normal.value.count(),len(normal))}，预热期覆盖 {pct(warm.value.count(),len(warm))}。未核验、未公开或已知版本不确定的值留空。

## 时间与版本规则

- 使用项目 data/normalized/pilot_2019_2025/trading_calendar.parquet 的开放日。公告之后首个交易日为 available_from，严格大于公告日。
- 以 available_from ≤ trade_date 筛选，再按公告日和确定性版本 ID 选最新事件。核验失败事件构成缺失屏障。不能先过滤空值再选版本，否则可能恢复已被修订的历史值。
- value 为 V2 中已核验 original_value、此次新增原件的双路核验结果或独立核对的追溯调整值。候选数值和供应商缓存均未进入 value。
- version_id 为股票、报告期、公告日期和原件 URL 哈希。完整源路径、SHA-256、页码、标题、原文列保留。source_page 为 PDF 物理页码。每个公告日只选择一个全文版本，当日存在明确修订版时优先采用修订版。原始公告候选保存在 pit/version_index.csv，同日版本在下一交易日之前均不可用。
- 修订全文中无法可靠确认字段时，对该字段在修订生效日起设 version_uncertain，直到后续可靠版本出现。
- 公告日期对应实际使用版本。first_indexed 表示所获索引的最早全文版本，first_version_unconfirmed 表示最早可见版本本身明确为修订版。索引不足时不能保证首次披露，未检出的其他追溯调整可能存在。

## 历史预热覆盖

上市适用性沿用上一阶段报告期末不早于 stock_pool.list_date。预热期适用 {len(warm)//9} 份报告。2019 公告索引通过巨潮恢复 33 家公司，另 29 家上交所股票返回 HTTP 403，降低并发、改用分类查询仍失败。上交所替代查询未返回样本公告。2019FY 原件依据现存年度索引及原件另行恢复。公告索引获取失败不能证明公司未披露。""")
table(['预热报告','适用份数','取得原件份数','研究期末可用字段','2020-01-02 可用字段'],(
 [str(period.date()),len(g)//9,D[D.report_period.eq(period)&D.source_sha256.notna()].ticker.nunique(),pct(g.value.count(),len(g)),
 pct(startgrid[startgrid.report_period.eq(period)].value.count(),len(startgrid[startgrid.report_period.eq(period)]))]
 for period,g in warm.groupby('report_period')))
perstock=startgrid.groupby('ticker').value.count()
n_periods=startgrid[startgrid.value.notna()].groupby('ticker').report_period.nunique()
add(f"""2020-01-02 初始窗口为 2018FY、2019Q1、2019H1 和 2019Q3，共 {len(startgrid):,} 个适用字段，其中 {startgrid.value.count():,} 项可用。{sum(n_periods.eq(4))} 家四个报告期各至少有一项可用字段，{sum(perstock.eq(36))} 家九字段全部齐备。2019FY 在 2020 年实际公告后滚入窗口。已取得的 2019Q3 未发现推迟至 2020 年公告的情形。对未取得公告索引的股票，无法判断是否需回溯 2018Q3 等更早报告，已保留预热缺口。预热只作历史输入。

## 历史版本统计""")
table(['版本类别','报告版本数','事件数','核验通过','未核验/版本不确定'],(
 [k,known[known.version_kind.eq(k)].shape[0],len(g),g.value.count(),g.value.isna().sum()] for k,g in D.groupby('version_kind')))
add(f"""已知多版本字段中，最早版本值无法可靠核验的有 {len(first_unverified)} 项。最早取得版本本身标为修订的 {D[D.version_kind.eq('first_version_unconfirmed')].version_id.nunique()} 份报告，首次版本未用后续值回填。版本不确定事件共 {sum(D.verification_status.eq('version_uncertain'))} 项。中国石油 2022 年报 2023-03-30 A 股公告原件与 2023-04-07 上交所债券公告附件 SHA-256 一致，均保留公告证据，早一版本可从 2023-03-31 开放已核验 ROE。后一次为重发，统计在 subsequent 中。

## PIT 覆盖

研究期原始核验 11,870/13,257。当前截止日去重后 {pct(normal.value.count(),len(normal))}。FY 年末通常仍未公告，故同年末覆盖为零。""")
table(['报告年份','类型','适用字段','原始核验数','当年末可用','2025-12-31 可用'],(
 [y,k,len(g),BASE[(BASE.kind==k)&BASE.report_period.str.startswith(str(y))].original_value.count(),
 pct(g[KEYS].merge(select_asof(D,f'{y}-12-31')[KEYS+['value']],on=KEYS,how='left').value.count(),len(g)),pct(g.value.count(),len(g))]
 for (y,k),g in normal.groupby(['year','kind'])))
add('## 真实版本选择')
case=D[(D.ticker=='000552.SZ')&D.report_period.eq('2020-06-30')]
def value_at(f,day):
    x=select_asof(case[case.field.eq(f)],day)
    return '缺失' if x.empty or pd.isna(x.value.iloc[0]) else f'{x.value.iloc[0]:,.8g}'
days=['2020-08-20','2020-08-21','2021-08-24','2021-08-25']
table(['字段',*days],([f,*[value_at(f,day) for day in days]] for f in sorted(case.field.unique())))
add("""000552.SZ 2021H1 第 7 页明确追溯调整，原因为同一控制下企业合并。收入、归母净利润、ROE 取“上年同期调整后”，成本取第 43 页合并利润表 2020 半年度比较列。对 2020H1 五个期末资产负债字段，考虑已明确的合并口径变化且未取得同一口径期末调整值，从 2021-08-25 开始保守列为版本不确定。修订前原件值保持不变。

下表为上一阶段采用更新版的四份年报。恢复已取消的旧版本原件后独立提取并按真实时间开放。""")
cases=[]
for ticker,period in [('000688.SZ','2020-12-31'),('000937.SZ','2020-12-31'),('000937.SZ','2021-12-31'),('002114.SZ','2020-12-31')]:
    x=D[(D.ticker==ticker)&D.report_period.eq(period)]
    for date,g in x.groupby('announcement_date'):
        cases.append([ticker,period,str(date.date()),str(g.available_from.iloc[0].date()),g.value.count(),f'{g[g.field.eq("revenue")].value.iloc[0]:,.2f}'])
table(['股票','报告期','公告日','可用日','核验数/9（分子）','营业收入'],cases)
add(f"""## 完整性与未来信息泄漏检查

- 已回读 Parquet，股票/报告期/字段/公告日唯一，所有非空 value 均为 verified。重算并匹配 {len(source)} 份路径与 SHA-256。
- 所有 available_from 属于项目交易日历，严格晚于对应公告日。公告前截面和修订前截面通过真实样本验证。
- 2025FY 不存在，上市前期剔除。研究期目标保留统一适用分母。未取得报告的 2018—2019 适用项在覆盖表中计缺失，无可靠公告日期时不构造事件。
- 批量恢复的财报使用原 H1、Q1、Q3、FY 解析及 PDFKit 坐标复核，尚未全量人工双录。未全面识别所有财报中的历史追溯调整，具体已核验案例为 000552.SZ。
- 10 项单元测试全部通过，包括跨周末交易日、披露前后、四个年报真实版本、未知修订屏障、输入顺序稳定、上市日期、预热范围、截止及未核验值。执行 .venv/bin/python data/commodity/fundamental_v2/pit/test_selection.py。
- 本阶段保持特征及 Dataset 原状。

## 文件

fundamental_v2_pit_fields.parquet 为字段版本表。pit/documents.csv 保存选用文档、路径、公告与哈希，pit/version_index.csv 保存初次检索候选，包含另补中国石油 A 股公告。pit/warmup_missing_fields.csv 逐字段记录预热缺口。pit/evidence 保存新增版本原件文本、坐标复核结果，pit/selection.py 实现 PIT 查询。""")
(V/'fundamental_v2_pit_report.md').write_text('\n\n'.join(L)+'\n')
print('research',pct(normal.value.count(),len(normal)),'warmup',pct(warm.value.count(),len(warm)),'start',pct(startgrid.value.count(),len(startgrid)), 'sources',len(source),'first_unverified',len(first_unverified))
