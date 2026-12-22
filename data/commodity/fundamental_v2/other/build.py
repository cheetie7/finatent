from verify import *
import pandas as pd, hashlib
from data.commodity.fundamental_quarterly_verify import FIELDS
from data.commodity.fundamental_v2 import independent
independent.v=w
v=w.parent
r=v.parent
manifest=pd.read_csv(w/'manifest.csv')
h1=pd.read_parquet(v/'fundamental_h1_v2_fields.parquet').assign(kind='H1')
h1old=h1[h1.extraction_status=='summary_only']
h1old.to_csv(w/'h1_summary_evidence.csv',index=False)
allrows=[]
def append(a,source):
 a.update(source)
 a['field']='cash' if a['field']=='monetary_funds' else a['field']
 a['verification_status']='verified' if a['status']=='extracted' else ('manual_review_required' if a['status'] in ('statement_ambiguous','manual_review_required','column_ambiguous','unit_unknown') else 'failed')
 a['extraction_status']=a.pop('status')
 a['original_value']=a.get('normalized_value') if a['verification_status']=='verified' else None
 a['candidate_value']=a.pop('normalized_value',None)
 allrows.append(a)
def sourcecheck(file,kind):
 texts=json.loads((w/'extract'/(Path(file).stem+'.json')).read_text())
 cover=compact(''.join(texts[:22 if kind=="FY" else 12]))
 y=Path(file).stem[10:14]
 if '年度报告摘要' in cover[:250] or '季度报告摘要' in cover[:250]:return 'summary_only'
 if not re.search({'Q1':'第一季度|一季度|第1季度','Q3':'第三季度|三季度|第3季度','FY':'年度报告|年报'}[kind],cover) or y not in cover:return 'cover_uncertain'
 return 'full'
for x in manifest[manifest.source_status!='prelisting'].to_dict('records'):
 file=x['pdf_path']
 assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==x['sha256']
 x['source_type']='text'
 x['source_status']=sourcecheck(file,x['kind'])
 for a in parse(file):
  if x['source_status']!='full':
   a.update(status='manual_review_required',issue='封面或报告类型待核对')
  if a['status']=='extracted':
   check=verify(file,a)
   a['check']=check
   if check!='ok':a.update(status='manual_review_required',issue='独立坐标复核未通过 '+check)
  append(a,x)
for y,url in [(2021,'2021-08-26/1210859945.PDF'),(2022,'2022-08-24/1214372435.PDF')]:
 f=Path('data/commodity/fundamental_v2/other/pdf')/f'601699.SH_{y}Q2.pdf'
 if not f.exists():continue
 for a in json.loads((w/(f.stem+'.json')).read_text()):
  assert independent.verify(f,a)=='ok'
  append(dict(a,check='ok'),dict(ticker='601699.SH',report_period=f'{y}-06-30',kind='H1',pdf_url='https://static.cninfo.com.cn/finalpage/'+url,announcement_date=url[:10],sha256=hashlib.sha256(f.read_bytes()).hexdigest(),pdf_path=str(f),source_type='text',source_status='full'))
tables={}
for x in allrows:
 table,col=FIELDS[x['field']]
 if table not in tables:
  t=pd.read_parquet(r/'stock_inputs'/f'{table}.parquet')
  t.report_period=pd.to_datetime(t.report_period)
  tables[table]=t.set_index(['ticker','report_period'])
  assert tables[table].index.is_unique
 key=(x["ticker"],pd.Timestamp(x["report_period"]))
 val=tables[table].at[key,col] if key in tables[table].index else float("nan")
 x.update(vendor_value=val,vendor_field=table+'.'+col)
 a=x['original_value']
 if pd.isna(val):status='vendor_missing'
 elif a is None:status='not_comparable'
 else:
  tol=max(abs(a),abs(val))*1e-6 + (1e-4 if x['field']=='roe' else 1)
  x['difference']=a-val
  status='matched' if abs(a-val)<=tol else 'value_differs'
 x['comparison_status']=status
df=pd.DataFrame(allrows)
h1=h1[~h1.extraction_status.eq('summary_only')].assign(source_status='full')
df=pd.concat([df,h1],ignore_index=True)
keys=['ticker','report_period','field']
df=df.sort_values(keys).reset_index(drop=True)
for c in ('page','table_page','column_count','position','pdf_pages'):df[c]=df[c].astype('Int64')
assert len(df)==(319+385+385+384)*9 and not df.duplicated(keys).any()
assert df.groupby(keys[:2]).field.apply(set).map(lambda s:s==set(FIELDS)).all()
assert df.original_value.notna().equals(df.verification_status.eq('verified'))
assert df.loc[df.original_value.notna(),['page','raw_text','sha256','announcement_date','pdf_path','raw_unit','multiplier']].notna().all().all()
assert df.announcement_date.max()<='2025-12-31'
print(pd.crosstab(df.kind,df.verification_status))
print(df[df.source_status!='full'].pdf_path.unique())
df.to_parquet(v/'fundamental_v2_raw_fields.parquet',index=False)
df[df.original_value.isna()].to_csv(v/'fundamental_v2_failed_fields.csv',index=False,encoding='utf-8-sig')
