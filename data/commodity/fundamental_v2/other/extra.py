from download import fetch,w
import requests,re,json
from urllib.parse import urljoin
data={}
for t in ['601857.SH','603993.SH']:
 try:
  h={'Referer':'https://www.sse.com.cn/','User-Agent':'Mozilla/5.0'}
  url='https://query.sse.com.cn/security/stock/queryCompanyBulletin.do'
  resp=requests.get(url,params={'productId':t[:6],'beginDate':'2023-03-01','endDate':'2023-04-01','pageHelp.pageSize':100,'isPagination':'true','bulletinType':'L013'},headers=h,timeout=16)
  print(resp.status_code,resp.text[:150])
  for row in resp.json()['result']:
   if '年度报告' in row['TITLE'] and '摘要' not in row['TITLE']:
    print(row)
    data[t]=[urljoin('https://static.sse.com.cn/',row['URL']),row['SSEDATE'][:10]]
    break
 except Exception as e:print(e)
if '603993.SH' not in data:
 try:
  url='https://www.cmoc.com/html/InvestorMedia/PerformanceReport/Annual/6.html'
  a=requests.get(url,timeout=20);print(a.status_code)
  print([s.strip()[:250] for s in a.content.decode('utf8','ignore').splitlines() if '2022' in s or '2023/03' in s][:10])
 except Exception as e:print(e)
if '601857.SH' not in data:data['601857.SH']=['https://static.sse.com.cn/disclosure/bond/announcement/company/c/new/2023-04-07/136165_20230407_JKE6.pdf','2023-04-07']
(w/'extra.json').write_text(json.dumps(data))
for t,(url,date) in data.items():fetch((t,2022,url))
