from pathlib import Path
import pandas as pd, random
r=Path('data/commodity')
v=r/'fundamental_v2'
pool=pd.read_csv(r/'stock_pool.csv').set_index('ticker')
used=set(pd.read_parquet(r/'pilot/fundamental_h1_pilot_results.parquet').ticker)
seen=set()
rng=random.Random(20261217)
rows=[]
for year in [2020,2021,2022,2023,2024,2025,2020,2021,2022,2023,2024,2025,2020,2021,2022,2023,2024,2025,2024,2025]:
 a=pd.read_parquet(r/f'raw/cninfo/quarterly_{year}/quarterly_{year}_index.parquet')
 a=a[(a.quarter==2)&(a.status=='downloaded')&~a.ticker.isin(used)].sort_values('ticker')
 names=a.ticker.tolist()
 rng.shuffle(names)
 t=min(names,key=lambda t: (pool.loc[t,'sw_industry_at_disclosure'] in seen, t[-2:]!=('SH' if len(rows)%2==0 else 'SZ')))
 used.add(t)
 ind=pool.loc[t,'sw_industry_at_disclosure']
 seen.add(ind)
 rows.append(dict(a[a.ticker==t].iloc[0],industry=ind,name=pool.loc[t,'name']))
df=pd.DataFrame(rows)
print(df[['ticker','report_period','industry','name']])
df.to_csv(v/'sample.csv',index=False)
(v/'sample.paths').write_text('\n'.join(df.pdf_path)+'\n')
