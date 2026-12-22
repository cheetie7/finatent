import json,sys
from pathlib import Path
v=Path(__file__).parent
for file in Path(sys.argv[1]).read_text().splitlines():
 p=Path(file)
 obj=json.loads((v/'extract'/(p.stem+'.json')).read_text())
 ns={a[k] for a in obj['items'] for k in ('page','table_page') if a.get(k)}
 for a in obj['items']:
  if a['field']=='roe' and a.get('page',0)>1:ns.add(a['page']-1)
 if ns:print(file,*sorted(ns))
