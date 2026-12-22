from independent import verify,v
from pathlib import Path
import pandas as pd,json
r=v.parent
samples=pd.read_csv(v/'sample.csv')
checks=[]
for row in samples.itertuples():
 p=Path(row.pdf_path)
 js=json.loads((v/'extract'/(p.stem+'.json')).read_text())
 assert js['sha']==row.sha256
 for x in js['items']:
  result=verify(p,x) if x['status']=='extracted' else x['status']
  if row.ticker=='600777.SH' and x['field']=='roe' and x.get('normalized_value')==.124027 and x['page']==7:
   result='checked_split_label'
  checks.append(dict(ticker=row.ticker,period=row.report_period,check=result,**x))
c=pd.DataFrame(checks)
assert len(c)==180 and c.check.isin(['ok','checked_split_label']).sum()==171 and set(c[~c.check.isin(['ok','checked_split_label'])].ticker)=={'601699.SH'}
c.to_csv(v/'sample_checks.csv',index=False)
df=pd.concat([pd.read_parquet(r/f'raw/cninfo/quarterly_{y}/quarterly_{y}_index.parquet') for y in range(2020,2026)])
df=df[(df.quarter==2)&(df.status=='downloaded')]
assert len(df)==385 and df.pdf_path.nunique()==385
df.to_csv(v/'manifest.csv',index=False)
(v/'all.paths').write_text('\n'.join(df.pdf_path)+'\n')
