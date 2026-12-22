from verify import *
import pandas as pd
out=[]
for kind in ['Q1','Q3','FY']:
 for file in (w/f'{kind}.pilot').read_text().splitlines():
  for a in parse(file):
   check=verify(file,a) if a['status']=='extracted' else a['status']
   out.append(dict(kind=kind,pdf_path=file,check=check,**a))
df=pd.DataFrame(out)
df.to_csv(w/'pilot.csv',index=False)
print(df.groupby('kind').check.apply(lambda s:s.eq('ok').sum()))
