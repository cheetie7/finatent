from pathlib import Path
from data.commodity.fundamental_h1 import parse_pdf
import json
w=Path('data/commodity/fundamental_v2/other')
for p in (w/'pdf').glob('*Q2.pdf'):
 items=parse_pdf(p,int(p.stem[10:14]))
 (w/(p.stem+'.json')).write_text(json.dumps(items,ensure_ascii=False))
 ns={a[k] for a in items for k in ('page','table_page') if a.get(k)}
 if items[-1].get('page',0)>1:ns.add(items[-1]['page']-1)
 print(p,*sorted(ns))
