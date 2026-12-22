from download import a,w,r
import pandas as pd, json,hashlib
pool=pd.read_parquet(r/'stock_pool.parquet')
idx=pd.read_parquet(r/'annual_report_index.parquet')
idx[idx.ticker.isin(pool.ticker)&idx.fiscal_year.between(2020,2024)].to_csv(w/'annual_versions.csv',index=False)
records=[]
prev={(x['ticker'],x['fiscal_year']):x for x in json.loads((r/'historical_report_download_status.json').read_text())}
business=pd.read_parquet(r/'business_review.parquet').set_index('ticker')
for y in range(2020,2026):
 q=pd.read_parquet(r/f'raw/cninfo/quarterly_{y}/quarterly_{y}_index.parquet')
 for row in pool.itertuples():
  t=row.ticker
  for kind,md in [('Q1','03-31'),('Q3','09-30'),('FY','12-31')]:
   if y==2025 and kind=='FY':continue
   period=f'{y}-{md}'
   rec=dict(ticker=t,report_period=period,kind=kind,source_status='missing_index')
   records.append(rec)
   if pd.Timestamp(period)<pd.Timestamp(row.list_date):
    rec['source_status']='prelisting';continue
   if kind!='FY':
    x=q[(q.ticker==t)&(q.quarter==int(kind[1]))]
    if len(x)!=1 or x.iloc[0].status!='downloaded':continue
    x=x.iloc[0];p=__import__('pathlib').Path(x.pdf_path)
    url=x.pdf_url;date=x.announcement_date;sha=x.sha256
   else:
    g=a[(a.ticker==t)&(a.fiscal_year==y)]
    p=r/f'raw/cninfo/annual_pdf/{t}_{y}.pdf'
    sha=None
    if not len(g):
     if not (w/f'pdf/{t}_{y}.pdf').exists():continue
     p=w/f'pdf/{t}_{y}.pdf'
     url,date=json.loads((w/'extra.json').read_text())[t]
    else:
     if g.title.str.contains('取消').any():
      p=w/f'pdf/{t}_{y}.pdf'
      url=g[~g.title.str.contains('取消')].iloc[0].pdf_url
     elif y==2024:url=business.at[t,'annual_report_url']
     else:
      old=prev[t,y];url=old['url'];sha=old.get('sha256')
     x=g[g.pdf_url==url].iloc[0];date=x.announcement_date
   if not p.exists():continue
   h=hashlib.sha256(p.read_bytes()).hexdigest()
   if sha and h!=sha:raise ValueError(p)
   rec.update(pdf_path=str(p),sha256=h,pdf_url=url,announcement_date=str(date)[:10],source_status='indexed')
df=pd.DataFrame(records)
print(df.groupby(['kind','source_status']).size())
df.to_csv(w/'manifest.csv',index=False)
for kind in ['Q1','Q3','FY']:
 g=df[(df.kind==kind)&(df.source_status=='indexed')].sort_values('ticker')
 picks=[]
 for j in range(10):
  y=2020+j%(5 if kind=='FY' else 6)
  sub=g[g.report_period.str.startswith(str(y))&g.ticker.str.endswith('SZ' if (j+j//5)%2 else 'SH')&~g.ticker.isin(picks)]
  picks.append(sub.sample(n=1,random_state=20261217+j+len(kind)+ord(kind[-1])).iloc[0].ticker)
 sample=[g[(g.ticker==t)&g.report_period.str.startswith(str(2020+j%(5 if kind=='FY' else 6)))].iloc[0].pdf_path for j,t in enumerate(picks)]
 if not (w/f'{kind}.pilot').exists(): (w/f'{kind}.pilot').write_text('\n'.join(sample)+'\n')
 (w/f'{kind}.all').write_text('\n'.join(g.pdf_path)+'\n')
