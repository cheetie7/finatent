from pathlib import Path
import pandas as pd,hashlib,json
w=Path('data/commodity/fundamental_v2/other')
v=w.parent
r=v.parent
d=pd.read_parquet(v/'fundamental_v2_raw_fields.parquet')
keys=['ticker','report_period','field']
fail=pd.read_csv(v/'fundamental_v2_failed_fields.csv',encoding='utf-8-sig')
assert fail[keys].equals(d[d.original_value.isna()][keys].reset_index(drop=True)) and fail.issue.notna().all()
kinds=['Q1','H1','Q3','FY']
docs=d.drop_duplicates(keys[:2])
assert len(docs)==1473 and docs.sha256.nunique()==1473
for x in docs.itertuples():
 assert hashlib.sha256(Path(x.pdf_path).read_bytes()).hexdigest()==x.sha256
assert (d.report_period<d.announcement_date).all()
s=pd.read_parquet(r/'stock_pool.parquet')
grid=pd.DataFrame([(t,y,k,str(y)+'-'+md,str(listed)[:10]) for t,listed in zip(s.ticker,s.list_date) for y in range(2020,2026) for k,md in zip(kinds,['03-31','06-30','09-30','12-31']) if y!=2025 or k!='FY'],columns=['ticker','year','kind','report_period','list_date'])
pre=grid[grid.report_period<grid.list_date]
assert set(map(tuple,grid[grid.report_period>=grid.list_date][keys[:2]].values))==set(map(tuple,docs[keys[:2]].values))
pre.to_csv(w/'prelisting.csv',index=False)
av=pd.read_csv(w/'annual_versions.csv')
av=av[~av.is_summary&~av.is_h_share].copy()
for t,(url,date) in list(json.loads((w/'extra.json').read_text()).items())+[('601857.SH',('https://static.cninfo.com.cn/finalpage/2023-03-30/1216263101.PDF','2023-03-30'))]:
 av=pd.concat([av,pd.DataFrame([dict(ticker=t,fiscal_year=2022,title='2022年年度报告',announcement_date=date,pdf_url=url,source='补充公告')])],ignore_index=True)
av['selected']=av.pdf_url.isin(docs.pdf_url)
assert set(docs[docs.kind=='FY'].pdf_url)<=set(av.pdf_url)
av['local_path']=av.pdf_url.map(docs.set_index('pdf_url').pdf_path)
av['sha256']=av.pdf_url.map(docs.set_index('pdf_url').sha256)
for i,x in av[av.title.str.contains('取消')].iterrows():
 path=r/'raw/cninfo/annual_pdf'/f'{x.ticker}_{x.fiscal_year}.pdf'
 old=next(a for a in json.loads((r/'historical_report_download_status.json').read_text()) if a['ticker']==x.ticker and a['fiscal_year']==x.fiscal_year)
 if old['url']==x.pdf_url:
  av.loc[i,['local_path','sha256']]=[str(path),hashlib.sha256(path.read_bytes()).hexdigest()]
av.to_csv(w/'version_log.csv',index=False)
p=pd.read_csv(w/'pilot.csv')
for x in p[p.check=='ok'].itertuples():
 row=d[(d.pdf_path==x.pdf_path)&(d.field==('cash' if x.field=='monetary_funds' else x.field))].iloc[0]
 assert abs(row.original_value-x.normalized_value)<1e-5
u=d.pivot(index=keys[:2],columns='field',values='original_value')
assert not ((u.cash>u.current_assets)|(u.current_assets>u.total_assets)|(u.current_liabilities>u.total_liabilities)|(u.operating_cost<0)).any()
out=[]
add=out.append
def table(head,rows):
 add('| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows))
def pct(a,b):return f'{a}/{b} ({a/b:.2%})' if b else '—'
def coverage(g):return pct(g.original_value.count(),len(g))
def by(g):return [coverage(g[g.kind==k]) for k in kinds]+[coverage(g)]
add(f"""# Fundamental V2 原始财务字段核验

截至 2025-12-31，66 只股票共 1,473 份适用报告。九项字段通过 {coverage(d)}，剩余 {len(fail)} 项留空。金额为人民币元，cash 对应货币资金，资产负债表取期末，利润表及加权平均 ROE 取年初至报告期末，ROE 存小数。仅 original_value 可作核验通过值。candidate_value 可能未通过，禁止当作填充值。

## 原件与版本

适用性按报告期末与 stock_pool.list_date 判定。66 × 23 = 1,518 个报告期，45 个上市前组合见 [清单](other/prelisting.csv)，包含 001286.SZ 的 2023Q1。2025FY 不纳入。下载率按文件在库且可校验计算，全文识别另列。""")
table(['类型','上市前','下载/适用','通过报告类型检查','已核验字段','待复核','失败'],([k,(pre.kind==k).sum(),pct(len(g),len(g)),(g.source_status=='full').sum(),coverage(d[d.kind==k]),sum((fail.kind==k)&(fail.verification_status=='manual_review_required')),sum((fail.kind==k)&(fail.verification_status=='failed'))] for k in kinds for g in [docs[docs.kind==k]]))
add("""年报复用 313 份，新增 6 份。000688.SZ 2020、000937.SZ 2020 和 2021、002114.SZ 2020 采用更新版，取消件保留。额外补齐 [603993.SH 2022](https://static.cninfo.com.cn/finalpage/2023-03-18/1216148712.PDF) 和 [601857.SH 2022 上交所债券公告所附年报](https://static.sse.com.cn/disclosure/bond/announcement/company/c/new/2023-04-07/136165_20230407_JKE6.pdf)。后者按所用副本记录 2023-04-07，另存 [2023-03-30 A 股公告](https://static.cninfo.com.cn/finalpage/2023-03-30/1216263101.PDF) 线索，未证明两个版本逐字一致。

[年度公告原索引](other/annual_versions.csv) 包含排除项。[全文版本表](other/version_log.csv) 标明选用链接，非取消件优先沿用已有合格原件，未逐版重算。季度按现有下载索引选件，见 [清单](other/manifest.csv)。公告日对应所选版本，不保证首次披露，不能直接替代 PIT 日期。001337.SZ 2025Q3 文本不足，9 项全部隔离。

## 小样本验收

按年份、交易所轮换，基准种子 20261217，抽样规则见 other/manifest.py，固定清单见 other/*.pilot，年报抽样在最后两份补件前锁定。[逐项原文和核对结果](other/pilot.csv) 中 ok 为接受。批量前 Q1 87/90、Q3 76/90、FY 81/90，针对批量异常修正后再验如下。""")
table(['类型','核验通过','各原件通过数（每份 9 项）'],([k,pct(sum(g.check=='ok'),len(g)),'、'.join(f'{Path(path).stem} {sum(a.check=="ok")}' for path,a in g.groupby('pdf_path'))] for k,g in p.groupby('kind')))
add("""复用 H1 的合并表边界、行匹配及单位换算。pypdf 提取后由 PDFKit 按坐标重排行列，复核标题、日期、金额单位、字段、本期及比较金额，ROE 复核累计表头、百分号和所选列。两路共享页码和部分判定规则，属于自动交叉检查，未做全量人工双录。年报在定位合并利润表后通常再读五页，601899.SH 2020 年报第 16 页文本解析异常，未使用该页。样本接受项未发现确认错误，30 份样本无法排除其他版式风险。

## 批量复查与隔离

- 600121.SH 2020Q3 第 15 页四列营业收入取第 3 列 2,006,197,499.74 元，第 1 列 775,080,025.50 元为当季。仅当四列表头顺序明确且坐标复核通过才接受。
- 000571.SZ 2020Q3 取第 30 页累计利润表收入 817,760,025.44 元。第 3 页 ROE 取第 3 列 −13.44%，当季为 −6.21%。对只列累计和上年调整前后数的三季报，排除“本报告期末”对当季表头识别的干扰。
- 批量中确认过括号负号及“不适用”导致的误取。601857.SH 2020Q1 的 (1.3) 按 −0.013 保存，600961.SH 2020Q1 和 FY 的当期不适用，比较值不入表。已重跑核验，未发现仍在接受集中的已确认系统性误取。多列顺序、单位或坐标无法确认的候选均留空。
- 在可成对比较的记录中，未见现金超过流动资产、流动资产超过总资产、流动负债超过负债合计或营业成本为负。该检查不证明所有数值均正确。

## 字段覆盖率

各格为核验通过数 / 适用目标数。""")
table(['字段',*kinds,'合计'],[[f,*by(g)] for f,g in d.groupby('field')]+[['全部',*by(d)]])
add('## 分年覆盖率')
table(['年份',*kinds,'合计'],([y,*by(g)] for y,g in d.groupby(d.report_period.str[:4])))
add('## 缓存比较与 H1 计数')
table(['类型','一致','不同','缓存空','有缓存但原件未通过'],([k,*[sum(g.comparison_status==a) for a in ['matched','value_differs','vendor_missing','not_comparable']]] for k,g in list(d.groupby('kind'))+[('合计',d)]))
add("""金额容差为两值绝对值较大者 × 10⁻⁶ 加 1 元，ROE 加 0.0001。缓存只供对照，不参与选列。原 H1 的 2,931 一致 + 239 不同 = 3,170 通过。4 个 vendor_missing 优先按缓存空分类，均无已通过原件值，分别为 600961.SH 2020—2022 三个 H1 的 ROE 及 600397.SH 2025H1 的极端 ROE（−328.34%，保留候选待复核）。另 291 个不可比，四类合计 3,465，无丢行。

本次仅替换 601699.SH 2021、2022 两个 H1 摘要对应的 18 个空值，全文核验均通过，净增 15 个一致、3 个不同。[原摘要证据](other/h1_summary_evidence.csv) 单独保留。沿用 H1 之前的 16 项图像复核结果。

## 剩余缺失与完整性""")
table(['提取状态',*kinds,'总数'],([a,*[sum(g.kind==k) for k in kinds],len(g)] for a,g in fail.groupby('extraction_status')))
add('主要原因包括合并表或累计表头未定位、列数与附注不清、归母净利润跨行、ROE 与增减幅混排。table_not_found 也包括无法确认表头，不等同于原件没有报表。Q3 累计 ROE 是重点缺口。失败表逐行保存 issue。')
table(['原因','条数'],fail.issue.value_counts().items())
add(f"""已回读 Parquet 和 CSV，股票、报告期、字段三元键唯一，每期九字段齐全，{len(d)} 条记录中 {len(fail)} 条空值与失败表键完全一致。1,473 个 PDF 的 SHA-256 均已重算核对。核验通过项均有公告日、文件路径、哈希、页码、单位、换算系数和原文。路径以 stock-research-agent 为根。

## 历史预热

研究首日 2020-01-02，按当日已可见最近四期，若最新为 2019Q3，需 2018FY 和 2019Q1、H1、Q3。2019FY 在 2020 年披露后滚入窗口，因此建议准备 2018FY 及 2019 全年四期，按上市和实际可用日期筛选，延迟或缺报时可能还需回溯。未补采预热期，未改变 PIT、特征、标签或 Dataset。

## 分股票覆盖率""")
table(['代码',*kinds,'合计'],([t,*by(g)] for t,g in d.groupby('ticker')))
(v/'fundamental_v2_raw_fields_report.md').write_text('\n\n'.join(out)+'\n')
print(coverage(d),len(fail),fail.verification_status.value_counts(),av.selected.sum())
