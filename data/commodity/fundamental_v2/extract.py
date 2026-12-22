from pathlib import Path
import sys,hashlib,json,logging
from data.commodity.fundamental_h1 import parse_pages, PdfReader
logging.disable(logging.WARNING)
for arg in sys.argv[1:]:
 p=Path(arg)
 out=Path(__file__).parent/'extract'/(p.stem+'.json')
 if not out.exists():
  try:
   pages=[pg.extract_text() or "" for pg in PdfReader(p).pages]
   items=parse_pages(pages,int(p.stem[-6:-2]))
   data=dict(sha=hashlib.sha256(p.read_bytes()).hexdigest(),count=len(pages),cover=pages[0][:400],items=items)
  except Exception as e:
   raise RuntimeError(str(p)) from e
  out.write_text(json.dumps(data,ensure_ascii=False))
