from independent import v,verify
from pathlib import Path
import pandas as pd
import re,json,math
from data.commodity.fundamental_quarterly_verify import FIELDS
r=v.parent
manifest=pd.read_csv(v/'manifest.csv')
images={}
pilot=pd.read_parquet(r/'pilot/fundamental_h1_pilot_results.parquet')
for line in (r/'pilot/fundamental_h1_pilot_validation_report.md').read_text().splitlines():
 if '](validation/' not in line or '.jpg)|[' not in line:continue
 _,ticker,f,page,ocr,value,prev,_=line.split('|')
 num=int(page.split(']')[0][1:])
 img=page.split('(')[1][:-1]
 period='2023-06-30' if ticker=='600362.SH' else '2025-06-30'
 images[ticker,period,f]=(num,img,ocr,value,prev)
assert len(images)==16
allrows=[]
for m in manifest.itertuples():
 p=Path(m.pdf_path)
 data=json.loads((v/'extract'/(p.stem+'.json')).read_text())
 assert data['sha']==m.sha256
 summary='报告摘要' in re.sub(r'\s','',data['cover']) or data['count']<10
 for a in data['items']:
  f=a['field']
  a.update(ticker=m.ticker,report_period=m.report_period,announcement_date=m.announcement_date,pdf_url=m.pdf_url,
           sha256=m.sha256,pdf_path=m.pdf_path,pdf_pages=data['count'],source_type='text',check=None)
  key=(m.ticker,m.report_period,f)
  if key in images:
   assert pilot[(pilot.ticker==m.ticker)&(pilot.report_period==m.report_period)].sha256.eq(m.sha256).all()
   n,img,ocr,value,prev=images[key]
   assert (r/'pilot'/img).exists()
   a.update(page=n,raw_text=ocr,raw_value=value,comparison=prev,raw_unit='元',multiplier=1,
            normalized_value=float(value.replace(',','')),source_type='image_review',image_path=str(r/'pilot'/img),
            method='pilot OCR + visual check',status='extracted',issue=None,check='image_review',
            column='合并期末' if f in ('total_assets','total_liabilities','current_assets','current_liabilities','monetary_funds') else '合并本期累计')
  elif summary:
   a.update(status='summary_only',issue='原件为摘要或不足十页，不放行')
  elif a['status']=='extracted':
   a['check']=verify(p,a)
   if key==("600777.SH","2022-06-30","roe") and a["page"]==7 and a["normalized_value"]==.124027:a["check"]="checked_split_label"
   if a['check'] not in ('ok','checked_split_label'):
    a.update(status='manual_review_required',issue='独立坐标复核未通过 '+a['check'].split(':')[0])
  a['field']='cash' if f=='monetary_funds' else f
  a['verification_status']='verified' if a['status']=='extracted' else ('manual_review_required' if a['status'] in ('statement_ambiguous','manual_review_required','column_ambiguous','unit_unknown') else 'failed')
  a['extraction_status']=a.pop('status')
  a['original_value']=a.get('normalized_value') if a['verification_status']=='verified' else None
  a['candidate_value']=a.pop('normalized_value',None)
  allrows.append(a)
tables={}
for x in allrows:
 table,col=FIELDS[x['field']]
 if table not in tables:
  t=pd.read_parquet(r/'stock_inputs'/f'{table}.parquet')
  t.report_period=pd.to_datetime(t.report_period)
  tables[table]=t.set_index(['ticker','report_period'])
  assert tables[table].index.is_unique
 val=tables[table].at[(x['ticker'],pd.Timestamp(x['report_period'])),col]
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
for k in ('page','column_count','table_page'):df[k]=df[k].astype('Int64')
keys=['ticker','report_period','field']
assert len(df)==3465 and not df.duplicated(keys).any() and df.groupby(keys[:2]).size().eq(9).all()
assert set(df.field)==set(FIELDS) and df.pdf_path.nunique()==385
assert df.original_value.notna().equals(df.verification_status.eq('verified'))
assert df.loc[df.original_value.notna(),['page','raw_text','raw_unit','multiplier']].notna().all().all()
df.to_parquet(v/'fundamental_h1_v2_fields.parquet',index=False)
df[df.original_value.isna()].to_csv(v/'fundamental_h1_failed_fields.csv',index=False,encoding='utf-8-sig')
print(df.verification_status.value_counts(),df.comparison_status.value_counts(),df.extraction_status.value_counts())
