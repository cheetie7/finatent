from pathlib import Path
import json,sys,logging
from pypdf import PdfReader
logging.disable(logging.WARNING)
w=Path(__file__).parent
for filename in sys.argv[1:]:
 p=Path(filename)
 dest=w/'extract'/f'{p.stem}.json'
 if dest.exists():continue
 reader=PdfReader(p)
 texts=[]
 for j,page in enumerate(reader.pages):
  try:texts.append(page.extract_text() or "")
  except Exception as exc:
   print(p,j+1,type(exc).__name__);texts.append("")
  if j>22 and 'Q' not in p.stem and any('合并利润表' in s.replace(' ','') and '营业' in s for s in texts[-6:-5]):break
 dest.write_text(json.dumps(texts,ensure_ascii=False))
