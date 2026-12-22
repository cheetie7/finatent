import requests,pandas as pd,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
w=Path('data/commodity/fundamental_v2/other')
r=w.parents[1]
a=pd.read_parquet(r/'annual_report_index.parquet')
a=a[a.ticker.isin(pd.read_parquet(r/'stock_pool.parquet').ticker)&a.fiscal_year.between(2020,2024)&~a.is_summary&~a.is_h_share]
def fetch(x):
 t,y,url=x
 p=w/'pdf'/f'{t}_{y}.pdf'
 if p.exists():return
 try:
  res=requests.get(url,timeout=45)
  res.raise_for_status()
  assert res.content.startswith(b'%PDF')
  p.write_bytes(res.content)
  print(t,y,len(res.content))
 except Exception as e:print(t,str(e)[:190])
if __name__=='__main__':
 jobs=[]
 for (t,y),g in a.groupby(['ticker','fiscal_year']):
  if g.title.str.contains('取消').any():
   jobs.append((t,y,g[~g.title.str.contains('取消')].iloc[0].pdf_url))
 with ThreadPoolExecutor(4) as ex:list(ex.map(fetch,jobs))
