from pathlib import Path
import pandas as pd,json,re
v=Path(__file__).parent
df=pd.read_parquet(v/'fundamental_h1_v2_fields.parquet')
bad=pd.read_csv(v/'fundamental_h1_failed_fields.csv')
sample=pd.read_csv(v/'sample.csv')
checks=pd.read_csv(v/'sample_checks.csv')
keys=['ticker','report_period','field']
assert set(map(tuple,bad[keys].values))==set(map(tuple,df[df.original_value.isna()][keys].values))
assert bad.issue.notna().all() and len(bad)==295
assert len(df)==3465 and not df.duplicated(keys).any() and df.sha256.nunique()==385
s=df[df.original_value.notna()]
assert len(s)==3170
L=['''# Fundamental V2｜2020–2025 半年报原始字段

**385 份索引文件全部处理，3,465 项中 3,170 项通过原件核验（91.49%）。** 309 份九项齐全，65 份部分可用，11 份全部留空。137 项待复核，158 项提取失败。未发现抽检中已确认的系统性误取。自动核验不能排除未检出的版式或原件版本问题。

[字段证据表](fundamental_h1_v2_fields.parquet) · [295 项失败和待复核清单](fundamental_h1_failed_fields.csv) · [原件索引](manifest.csv) · [20 份抽样清单](sample.csv) · [抽样逐字段核验](sample_checks.csv)

## 1. 新样本验收

使用 Python Random，种子 20261217。依据已下载 H1 索引，排除 pilot 的全部公司，按年份轮换，从代码排序后打乱的列表优先选未覆盖行业、交替沪深市场，20 家不重复。行业来自股票池的披露时行业字段，只用于分层；陕西能源行业标签缺失。不同公司不代表所有模板均已覆盖，之前的缺失诊断曾检查全体摘要。

首轮 121/180（67.22%），未通过。保留 [首轮结果](first/)。[H1 模块](../fundamental_h1.py) 做了针对性修改。排除没有半年末列且明确标有调整数的年初准则调整表，支持 6 月末对当年 1 月 1 日、全角序号、附注前缀，以及同表同页最多四行的归母说明。未放宽对不明单位或不明列的要求。原 11 项测试通过。

同批复验 171/180（95.00%）。这是修复后原样本复验，未另换样本。由 PDFKit 在原页按字符位置重新聚行，检查合并表标题、日期、金额单位、字段、本期和比较金额，ROE 检查报告期与上年同期表头、百分号和本期读数。170 项由独立程序确认，600777.SH [第 7 页](check/600777.SH_2022Q2-7.txt) 标签断行，经坐标文本单独核对为 12.4027%，比较期 2.4070%，扣非 12.3222%。其余 9 项来自 601699.SH 2022 年仅 4 页的摘要。未替补、未用缓存作为答案。已接受项未发现确定错误，达到用户要求后才处理剩余文件。

|代码|报告期|行业|首轮|复验通过|失败|
|---|---|---|---:|---:|---:|''']
for x in sample.itertuples():
 a=json.loads((v/'first'/(Path(x.pdf_path).stem+'.json')).read_text())
 first=sum(q['status']=='extracted' for q in a['items'])
 g=df[(df.ticker==x.ticker)&(df.report_period==x.report_period)]
 cnt=g.original_value.count()
 assert cnt==checks[checks.ticker==x.ticker].check.isin(['ok','checked_split_label']).sum()
 L.append(f"|[{x.ticker}](../{Path(x.pdf_path).resolve().relative_to(v.parent)})|{x.report_period}|{x.industry if pd.notna(x.industry) else '未标注'}|{first}|{cnt}|{9-cnt}|")
L.append('''
## 2. 质量统计

每个 ticker、report_period、field 只有一条。每个文件恰好九项，385 个 SHA-256 与下载索引逐份一致。库存 385 份包含 601699.SH 2021 和 2022 两份实际摘要，18 项全部隔离，未当作全文。分母包含所有失败和待复核项。覆盖率仅计 original_value，候选数值不计入。
''')
for title,group in [('字段',df.field),('年份',df.report_period.str[:4])]:
 L.extend([f'|{title}|目标|通过|覆盖率|待复核|失败|缓存一致|不同|缓存空|其余不可比|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
 for k,g in list(df.groupby(group))+[('合计',df)]:
  n=g.original_value.count()
  L.append('|'+ '|'.join(map(str,[k,len(g),n,f'{n/len(g):.2%}',g.verification_status.eq('manual_review_required').sum(),g.verification_status.eq('failed').sum(),*[g.comparison_status.eq(z).sum() for z in ['matched','value_differs','vendor_missing','not_comparable']]]))+'|')
 L.append('')
L.append('''3,153 项由 PDFKit 独立坐标检查通过，1 项跨行 ROE 单独核对，另 16 项来自[此前的 OCR 加逐行图像复核](../pilot/fundamental_h1_pilot_validation_report.md)，复用前核对了文件哈希。没有仅凭 OCR 放行的金额。这次未新增 OCR 识别。原件核验指读数和口径核对，不证明首次披露版本或 PIT 可用性。

缓存比较沿用季度容差，取双方较大绝对值乘 10⁻⁶，再加 1 元或 ROE 的 0.0001。2,931 项在容差内，239 项不同，均保留原件值。缓存缺失 4 项均为 ROE，另有 291 项缓存存在但原件未放行。缓存一致率不用于评估提取准确率。

## 3. 隔离与分层抽检

|未通过原因|项数|处理|
|---|---:|---|
|table_not_found|104|13 份未定位两张合并表，含连续六年 601088.SH。不能仅凭文本未命中推断为扫描件。|
|column_ambiguous|77|附注、空位或列数不明 48 项，期次表头不足 28 项，ROE 表头不足 1 项。|
|statement_ambiguous|38|重复候选或多个指标口径，未自动取第一行。|
|field_not_found|36|限定报表或摘要内未可靠定位标签。|
|manual_review_required|21|20 项独立复核未通过，另有 1 项极端 ROE。|
|summary_only|18|两份摘要均未替换或填补。|
|unit_unknown|1|加权平均收益率缺少明确百分号。|

其中列、重复口径、单位和单独复核四类合计 137 项。失败清单以 verification_status 分流，包含所有未放行记录。以下检查在批量完成后按年份、异常幅度、版式和单位选取。

- [601857.SH 2020 第 60 页](check/601857.SH_2020Q2-60.txt) 四列依次为两列合并、两列公司。成本附注 39，本期 (770,193) 百万元，比较期 (944,943)。按减项成本正额记录 770,193,000,000 元。
- [000060.SZ 2020 第 44 页](check/000060.SZ_2020Q2-44.txt) 同时出现半年末、年初、上年末三个日期。超出两列规则的金额已隔离。已放行两列表头中未发现同时含年初和上年末的情形。
- [600188.SH 2021 第 84 页](check/600188.SH_2021Q2-84.txt) 合并营业成本 50,451,680 千元，比较列 102,729,688。[000737.SZ 同年](check/000737.SZ_2021Q2-74.txt) 收入和成本与缓存差距大，核对本期列为 556,920,167.97 和 424,726,673.96 元。
- [601069.SH 2022 第 44 页](check/601069.SH_2022Q2-44.txt) 归母 −38,570,482.77 元，[第 6 页](check/601069.SH_2022Q2-6.txt) ROE −2.14%，两项与缓存异号。仍取当期原件。[600397.SH 2022](check/600397.SH_2022Q2-5.txt) −41.53%，未取扣非 −41.26%。
- [300139.SZ 2023](check/300139.SZ_2023Q2-12.txt) 原件 3.75%，比较期 −1.21%，未按缓存符号改值。[600961.SH 2023](check/600961.SH_2023Q2-6.txt) 52.46% 为本期，比较期不适用。
- [600985.SH 2024](check/600985.SH_2024Q2-74.txt) 部分金额在独立文本中连写，六项未通过的候选均隔离。
- [600490.SH 2025 第 54 页](check/600490.SH_2025Q2-54.txt) 附注七、61，收入 2,674,498,452.19、成本 2,424,607,074.61 元，均与缓存相差一倍以上。原件列明确，保留差异。[600988.SH](check/600988.SH_2025Q2-57.txt) 半年累计表头错行，三项暂留空。[600397.SH](check/600397.SH_2025Q2-6.txt) −328.34% 超过 ±100% 复核阈值，仅保留候选 −3.2834。

对同时有数值的项目检查了货币资金与流动资产、流动资产与总资产、流动负债与总负债的大小关系，未发现倒置。未执行财务比率或训练样本构建。

## 4. 读取约定

- original_value 为可用原件值，candidate_value 用于审计，未放行时禁止当作回填来源。vendor_value 仅供对照。现金字段使用 cash。利润表取合并年初至六月末累计额，资产负债表取六月末，金额单位元，ROE 为加权平均小数。
- raw_unit、multiplier、raw_value、comparison、header_text、raw_text 保留单位、原数、比较列和上下文。图像项另有 image_path。pdf_path 和 image_path 相对仓库根目录；页码从 1 开始。缺失记录没有可靠页码时保留空值及 issue。announcement_date 来自原下载索引。
- [抽取记录](extract/) 保留初始解析状态。[坐标文本](check/) 以 PDF 文件名和页码命名。该目录只包含核对所需页。旧 Q1/Q3 核验器未接入，未改动 V1、PIT、标签、Dataset 或训练切分。
''')
s='\n'.join(L)
page=int(df[(df.ticker=='600985.SH')&(df.report_period=='2024-06-30')&(df.field=='revenue')].page.iloc[0])
s=s.replace('600985.SH_2024Q2-74.txt',f'600985.SH_2024Q2-{page}.txt')
for link in re.findall(r'\]\(([^)]+)\)',s):
 assert (v/link).exists(),link
(v/'fundamental_h1_batch_report.md').write_text(s)
