from pathlib import Path
import hashlib,json
import pandas as pd
from selection import KEYS, available_dates, select_asof
P=Path(__file__).parent
V=P.parent
R=V.parent
BASE=pd.read_parquet(V/'fundamental_v2_raw_fields.parquet')
DOC=pd.read_csv(P/'documents.csv')
FIELDS=sorted(BASE.field.unique())
SESSIONS=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet('data/normalized/pilot_2019_2025/trading_calendar.parquet').query('is_open').trade_date)).sort_values()
rows=[]
def event(doc,field,value,page,text,state,reason,version_kind=None):
    url=doc['pdf_url']
    period=doc['report_period']
    vid=hashlib.sha256(f"{doc['ticker']}|{period}|{doc['announcement_date']}|{url}".encode()).hexdigest()[:24]
    rows.append(dict(ticker=doc['ticker'],report_period=period,field=field,value=value,
        announcement_date=doc['announcement_date'],version_id=vid,verification_status=state,
        source_path=doc.get('path'),source_sha256=doc.get('sha256'),source_page=page,
        source_url=url,source_title=doc['title'],source_text=text,version_kind=version_kind,
        failure_reason=reason,kind=doc['kind']))
for (ticker,period),group in DOC.groupby(['ticker','report_period']):
    for index,doc in enumerate(group.sort_values(['announcement_date','pdf_url']).to_dict('records')):
        version_kind='subsequent' if index else ('first_version_unconfirmed' if doc['revision'] else 'first_indexed')
        missing_state='version_uncertain' if index or doc['revision'] else 'unverified'
        if doc['base']:
            inputs=BASE[BASE.pdf_url.eq(doc['pdf_url'])].set_index('field')
            for f in FIELDS:
                x=inputs.loc[f]
                ok=x.verification_status=='verified' and pd.notna(x.original_value)
                event(doc,f,x.original_value if ok else None,x.page,x.raw_text,'verified' if ok else missing_state,x.issue if not ok else None,version_kind)
        else:
            evidence=P/'evidence'/doc['pdf_url'].split('/')[-1].split('.')[0]/'fields.json'
            payload=json.loads(evidence.read_text()) if evidence.exists() else {}
            items={('cash' if x['field']=='monetary_funds' else x['field']):x for x in payload} if isinstance(payload,list) else {}
            for f in FIELDS:
                x=items.get(f,{})
                ok=x.get('verified',False) and x.get('normalized_value') is not None
                reason=None if ok else x.get('check') or x.get('issue') or (payload.get('error') if isinstance(payload,dict) else None) or doc['status']
                event(doc,f,x.get('normalized_value') if ok else None,x.get('page'),x.get('raw_text'),'verified' if ok else missing_state,reason,version_kind)

# Independently reviewed 2021H1 comparative columns. Period is explicitly 2020H1.
source=DOC[(DOC.ticker=='000552.SZ')&(DOC.report_period=='2021-06-30')&DOC.base].iloc[0].to_dict()
source['report_period']='2020-06-30'
source['title']='2021年半年度报告，2020年同期追溯调整'
source['kind']='H1'
for f,value,page,text in [
    ('revenue',1895633668.53,7,'营业收入（元） 2,249,581,478.16 1,890,595,326.27 1,895,633,668.53 18.67%（上年同期调整后）'),
    ('parent_net_profit',273402418.78,7,'归属于上市公司股东的净利润（元） 286,672,895.61 276,682,575.92 273,402,418.78 4.85%（上年同期调整后）'),
    ('roe',.0348,7,'加权平均净资产收益率 3.35% 3.53% 3.48% -0.13%（上年同期调整后）'),
    ('operating_cost',1384337629.65,43,'合并利润表 单位：元 项目 2021 年半年度 2020 年半年度 其中：营业成本 1,589,237,828.40 1,384,337,629.65'),
]:
    event(source,f,value,page,text,'verified',None,'retrospective_adjustment')
# The restatement also changes consolidation scope. No period-end balance sheet for 2020H1
# is disclosed in this comparative table; conservatively invalidate those five fields.
for f in ['cash','total_assets','total_liabilities','current_assets','current_liabilities']:
    event(source,f,None,7,'追溯调整或重述原因 同一控制下企业合并；资产列为本报告期末及上年度末','version_uncertain','2020H1 合并口径变化，未核实重述期末余额','retrospective_adjustment')

df=pd.DataFrame(rows)
df['announcement_date']=pd.to_datetime(df.announcement_date).astype('datetime64[ns]')
df['report_period']=pd.to_datetime(df.report_period).astype('datetime64[ns]')
df['available_from']=available_dates(df.announcement_date,SESSIONS)
df['source_page']=df.source_page.astype('Int64')
df['warmup']=df.report_period.lt('2020-01-01')
df=df.sort_values(KEYS+['announcement_date','version_id']).reset_index(drop=True)
assert not df.duplicated(KEYS+['announcement_date']).any()
assert not df.duplicated(KEYS+['version_id']).any()
assert (df.announcement_date>df.report_period).all()
assert df.value.notna().equals(df.verification_status.eq('verified'))
assert df.loc[df.value.notna(),['source_path','source_sha256','source_page']].notna().all().all()
assert (df.available_from.dropna()>df.loc[df.available_from.notna(),'announcement_date']).all()
# Exact calendar succession, no later record can be visible earlier.
assert df.available_from.equals(available_dates(df.announcement_date,SESSIONS))
assert not df.report_period.eq('2025-12-31').any()
df.to_parquet(V/'fundamental_v2_pit_fields.parquet',index=False)
print(df.groupby(['warmup','verification_status']).size().to_string())
print('end',select_asof(df,'2025-12-31').groupby('warmup').value.count())
