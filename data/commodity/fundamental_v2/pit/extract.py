from pathlib import Path
import sys,json,subprocess,logging,re
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from pypdf import PdfReader
from data.commodity.fundamental_h1 import parse_pages,compact
from data.commodity.fundamental_v2 import independent
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'other'))
import parse
import verify
logging.disable(logging.WARNING)
def extract(row):
    source=Path(row['path'])
    work=P/'evidence'/row['pdf_url'].split('/')[-1].split('.')[0]
    work.mkdir(parents=True,exist_ok=True)
    result=work/'fields.json'
    if result.exists():return
    (work/'extract').mkdir(exist_ok=True);(work/'check').mkdir(exist_ok=True)
    year=int(row['report_period'][:4])
    try:
        reader=PdfReader(source)
        texts=[]
        for n,page in enumerate(reader.pages):
            try:texts.append(page.extract_text() or '')
            except Exception:texts.append('')
            if row['kind']=='FY' and n>22 and any('合并利润表' in compact(s) and '营业' in s for s in texts[-6:-5]):break
        (work/'extract'/f'{source.stem}.json').write_text(json.dumps(texts,ensure_ascii=False))
        cover=compact(''.join(texts[:22 if row['kind']=='FY' else 12]))
        expected={'Q1':'第一季度|一季度|第1季度','Q3':'第三季度|三季度|第3季度','FY':'年度报告|年报','H1':'半年度报告|半年报|中期报告'}[row['kind']]
        if str(year) not in cover or not re.search(expected,cover) or '报告摘要' in cover[:250] or '报告正文' in cover[:250]:
            raise ValueError('report cover uncertain')
        parse.w=verify.w=independent.v=work
        items=parse_pages(texts,year) if row['kind']=='H1' else parse.parse(source)
        pages={a[k] for a in items for k in ('page','table_page') if a.get(k)}
        for a in items:
            if a['field']=='roe' and a.get('page',0)>1:pages.add(a['page']-1)
        if pages:
            subprocess.run(['/private/tmp/fundamental-v2-pit-check',str(work/'check')],input=str(source)+' '+' '.join(map(str,sorted(pages)))+'\n',text=True,check=True)
        for item in items:
            if item['status']=='extracted':
                try:check=(independent.verify if row['kind']=='H1' else verify.verify)(source,item)
                except Exception as exc:check=type(exc).__name__
                if item['field']=='roe' and row['kind']=='H1' and re.search(r'收益率(?:[（(][%％][）)])?(?:不适用|[（(]\d)',compact(item['raw_text'])):check='roe_current_uncertain'
                item['check']=check
                item['verified']=check=='ok'
            else:item['verified']=False
        result.write_text(json.dumps(items,ensure_ascii=False))
    except Exception as exc:
        result.write_text(json.dumps({'error':str(exc)},ensure_ascii=False))
if __name__=='__main__':
    rows=pd.read_csv(P/'documents.csv').to_dict('records')
    jobs=[r for r in rows if not r['base'] and r['status'] in ('local','downloaded')]
    print('jobs',len(jobs),flush=True)
    with ProcessPoolExecutor(6) as ex:
        for i,_ in enumerate(ex.map(extract,jobs),1):
            if i%20==0:print(i,flush=True)
