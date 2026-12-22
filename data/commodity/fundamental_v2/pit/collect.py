"""Collect missing official warm-up and historical versions in an isolated directory."""
from pathlib import Path
import json
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from data.commodity.fundamental_quarterly_sources import API, HEADERS, _quarter
R=Path('data/commodity')
V=R/'fundamental_v2'
P=V/'pit'
POOL=pd.read_parquet(R/'stock_pool.parquet').set_index('ticker')
BASE=pd.read_parquet(V/'fundamental_v2_raw_fields.parquet')
BASE_DOC=BASE.drop_duplicates(['ticker','report_period'])
A=pd.read_parquet(R/'annual_report_index.parquet')
OLD=json.loads((R/'historical_report_download_status.json').read_text())
OLD={x['url']:x for x in OLD if x.get('sha256') and x.get('path')}
LOCAL={x.pdf_url:dict(path=x.pdf_path,sha256=x.sha256) for x in BASE_DOC.itertuples()}
LOCAL.update(OLD)
def get_index(ticker):
    path=P/'index'/f'{ticker}.json'
    if path.exists():return
    annual=json.loads((R/'raw/cninfo/annual_index'/f'{ticker}.json').read_text())
    org=next(x['orgId'] for x in annual['announcements'] if x.get('orgId'))
    search=dict(pageNum=1,pageSize=100,column='sse' if ticker.endswith('SH') else 'szse',tabName='fulltext',
        stock=f'{ticker[:6]},{org}',category='category_yjdbg_szsh;category_bndbg_szsh;category_sjdbg_szsh;category_ndbg_szsh;',
        seDate='2019-01-01~2019-12-31',sortName='time',sortType='asc',isHLtitle='true')
    for _ in range(3):
        try:
            resp=requests.post(API,headers=HEADERS,data=search,timeout=25);resp.raise_for_status()
            data=resp.json()
            if data.get('hasMore'):raise ValueError('incomplete')
            path.write_text(json.dumps(data,ensure_ascii=False));return
        except Exception as e: error=str(e)
    print('INDEX FAIL',ticker,error,flush=True)

def record(ticker,year,quarter,title,date,url):
    period=str(pd.Period(f'{year}Q{quarter}').end_time.date())
    if year<2018 or year>2025 or (year==2018 and quarter!=4) or (year==2025 and quarter==4):return None
    if period<str(POOL.at[ticker,'list_date'])[:10] or date<=period or date>'2025-12-31':return None
    if re.search('摘要|英文|H股|H 股|正文|取消公告|业绩预告|业绩快报',title):return None
    if '报告' not in title and '半年报' not in title:return None
    notice=bool(re.search(r'关于.*(?:报告|财务).*?(?:更正|修订|调整|补充)|(?:更正|修订|调整|补充)公告',title))
    if notice and not re.search('更正|修订|调整|补充',title):return None
    return dict(ticker=ticker,report_period=period,kind={1:'Q1',2:'H1',3:'Q3',4:'FY'}[quarter],title=title,
                announcement_date=date,pdf_url=url,notice=notice,revision=bool(re.search('更新后|更新版|更正|修订|修正|补充|调整',title)))
def inventory():
    records=[]
    for x in A[A.ticker.isin(POOL.index)&~A.is_summary&~A.is_h_share].itertuples():
        rec=record(x.ticker,x.fiscal_year,4,x.title,str(x.announcement_date)[:10],x.pdf_url)
        if rec:records.append(rec)
    for ticker in POOL.index:
        paths=[P/'index'/f'{ticker}.json']+[R/f'raw/cninfo/quarterly_{y}/index/{ticker}.json' for y in range(2020,2026)]
        for p in paths:
            if not p.exists():continue
            for x in json.loads(p.read_text()).get('announcements') or []:
                title=re.sub('<[^>]*>','',x['announcementTitle']);date=str(pd.to_datetime(x['announcementTime'],unit='ms',utc=True).tz_convert('Asia/Shanghai').date())
                match=re.search(r'20\d{2}',title); year=int(match[0]) if match else int(date[:4])
                q=_quarter(title,year,pd.Timestamp(date))
                if q is None and '年度报告' in title and '半年度' not in title:q=4
                if q is None and '半年报全文' in title:q=2
                if q is None:continue
                rec=record(ticker,year,q,title,date,'https://static.cninfo.com.cn/'+x['adjunctUrl'])
                if rec:records.append(rec)
    for x in BASE_DOC.itertuples():
        records.append(dict(ticker=x.ticker,report_period=x.report_period,kind=x.kind,title='V2原件',announcement_date=x.announcement_date,pdf_url=x.pdf_url,notice=False,revision=False))
    records.append(record('601857.SH',2022,4,'2022年年度报告','2023-03-30',
                          'https://static.cninfo.com.cn/finalpage/2023-03-30/1216263101.PDF'))
    df=pd.DataFrame(records).drop_duplicates('pdf_url',keep='first')
    df['base']=df.pdf_url.isin(BASE_DOC.pdf_url)
    # Full reports on the same date: explicit corrected version first, then the known V2 original.
    df['priority']=df.revision.astype(int)*4+df.base.astype(int)*2+df.title.str.contains('全文').astype(int)
    df=df.sort_values(['priority','pdf_url'],ascending=[False,True])
    df['selected']=False
    for _,g in df.groupby(['ticker','report_period','announcement_date']):
        full=g[~g.notice]
        # On same-day revision prefer explicit revision, otherwise keep existing selected original.
        df.loc[(full if len(full) else g).index[0],'selected']=True
    return df.sort_values(['ticker','report_period','announcement_date','pdf_url'])
def download(row):
    row=dict(row)
    url=row['pdf_url']
    if url in LOCAL:
        info=LOCAL[url];path=Path(info['path'])
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']:
            return dict(row,path=str(path),sha256=info['sha256'],status='local')
    if row['notice']:return dict(row,status='notice')
    name=f"{row['ticker']}_{row['report_period'][:4]}"+('' if row['kind']=='FY' else 'Q2' if row['kind']=='H1' else row['kind'])
    folder=P/'documents'/url.split('/')[-1].split('.')[0];folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+'.pdf')
    for _ in range(2):
        try:
            if not path.exists():
                resp=requests.get(url,timeout=45);resp.raise_for_status()
                if not resp.content.startswith(b'%PDF'):raise ValueError('not PDF')
                path.write_bytes(resp.content)
            return dict(row,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),status='downloaded')
        except Exception as e:error=str(e)
    print('PDF FAIL',url,error,flush=True)
    return dict(row,status='download_failed')
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(get_index,POOL.index[POOL.list_date.astype(str)<'2020']))
    df=inventory();df.to_csv(P/'version_index.csv',index=False)
    # Recover all selected full versions for warm-up and research period.
    rows=df[df.selected].to_dict('records')
    with ThreadPoolExecutor(12) as ex: results=list(ex.map(download,rows))
    pd.DataFrame(results).to_csv(P/'documents.csv',index=False)
    print(pd.DataFrame(results).groupby(['status','kind']).size(),flush=True)
