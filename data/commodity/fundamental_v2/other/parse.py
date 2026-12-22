from data.commodity.fundamental_h1 import TABLES,sections,rows,amount,header,compact
import re,json,sys
from pathlib import Path
w=Path(__file__).parent
def parse(path):
 stem=Path(path).stem
 year=int(stem[10:14])
 kind=stem[14:] or 'FY'
 texts=json.loads((w/'extract'/(stem+'.json')).read_text())
 pages=[[l.strip() for l in t.splitlines() if l.strip()] for t in texts]
 result={}
 cumulative=set()
 for n,ls in enumerate(pages,1):
  for j,l in enumerate(ls):
   if re.fullmatch(r'(?:\d+[、.．])?合并年初(?:到|至)报告期期?末利润表',compact(l)):
    cumulative.add(n)
    ls[j]='合并利润表'
   elif re.fullmatch(r'(?:\d+[、.．])?(?:母公司|合并)(?:本报告期|年初[到至]报告期末)利润表',compact(l)):
    ls[j]='母公司利润表'
 cover=compact(''.join(texts[:2]))
 bad=('年度报告摘要' in cover[:350] or '季度报告摘要' in cover[:350] or (kind=='FY' and len(texts)<15))
 end={'Q1':'3月31日','Q3':'9月30日','FY':'12月31日'}[kind]
 for (table,scope,start,title),n,lines in sections(pages):
  if start==n:
   meta=header(lines,table,scope,year)
   h=compact(meta['header_text']).replace('—','-').replace('至','-')
   four=False
   if table=='资产负债表':
    ok=re.search(fr'{year}年0?{end}.*(?:{year-1}年12月31日|{year}年0?1月0?1日)|期末余额(?:期初|年初|上年年末|上年度末)余额',h)
   else:
    expr={'FY':'度','Q1':'(?:第一季度|1-3月)','Q3':'(?:前三季度|1-9月)'}[kind]
    ok=re.search(fr'{year}年{expr}.*{year-1}年',h)
    if kind=='Q3' and ('7-9' in h or '第三季度' in h):
     four=bool(re.search(fr'{year}年第三季度.7-9月.{year-1}年第三季度.7-9月.{year}年前三季度.1-9月.{year-1}年前三季度.1-9月',h))
     ok=four
    if kind=='Q1' or (kind=='Q3' and n in cumulative):
     ok=ok or '本期发生额上期发生额' in h
    if kind=='Q3' and n in cumulative:meta['header_text']=meta['header_text'].replace('合并利润表','合并年初到报告期末利润表')
   if '调整数' in h or scope!='合并':ok=False
   meta.update(column_count=2 if ok else 0,table_page=n,title=title)
  if not ok:continue
  for f,label in TABLES[table].items():
   result.setdefault(f,dict(status='field_not_found',issue='表内无明确候选',table_page=start))
   for raw,tokens in rows(lines,label):
    item=dict(meta,field=f,page=n,raw_text=raw,method='合并表限定行匹配')
    if len(tokens)==3 and re.fullmatch(r'(?:附注)?[一二三四五六七八九十]+、?[（(][一二三四五六七八九十0-9]+[）)]',tokens[0]):
     item['note_number']=tokens.pop(0)
    if four:
     item.update(position=2,column='合并本期累计（第3列）')
     tokens=tokens[2:] if len(tokens)==4 else []
    item.update(amount(tokens,item))
    if four:item['column_count']=4
    if result[f].get('raw_text'):
     result[f].update(status='statement_ambiguous',issue='多个候选行',normalized_value=None)
    else:result[f]=item
 for table,fields in TABLES.items():
  for f in fields:
   result.setdefault(f,dict(status='table_not_found',issue='未定位明确合并表及累计表头'))
   result[f].update(field=f,statement='合并'+table)
 for n,ls in enumerate(pages[:24 if kind=='FY' else 6],1):
  for j,l in enumerate(ls):
   if not compact(l).startswith('加权平均净资'):continue
   h=compact(''.join(texts[max(0,n-2):n-1])+''.join(ls[:j]))[-1900:]
   raw='\n'.join(ls[j:j+5])
   tail=re.split('扣除|基本每股|本报告期末|非经常|上年度末|总资产',raw)[0]
   match=re.match(r'加权平均净资产收益率(?:[（(][%％][）)])?',compact(tail))
   if not match:continue
   nums=re.findall(r'[-−]?\d+(?:\.\d+)?[%％]?',tail)
   if not nums or not re.search('[%％]',tail):continue
   first=compact(tail)[match.end():]
   if not re.match(r'[-−]?\d|[(（]\d',first):continue
   neg=re.match(r'[（(](\d+(?:\.\d+)?)[）)]',first)
   col=0
   if kind=='Q3':
    if not re.search('年初[至到]报告期',h):continue
    if '上年初至上年报告' in h and len(nums) in (3,4) and not re.search('本报告期(?!末)',h):col=0
    elif re.search('本报告期(?!末)',h) and '上年初至上年报告' not in h and len(nums)==4 and '不适用' not in tail:col=2
    else:continue
   elif kind=='FY':
    if str(year) not in h or str(year-1) not in h:continue
   elif not re.search('本报告期|年初至报告期|本期',h):continue
   if not (nums[col].endswith(('%','％')) or '%' in match[0] or '％' in match[0]):continue
   val=float(nums[col].rstrip('%％').replace('−','-'))/100
   if neg and col==0:
    if neg[1]!=nums[0]:continue
    val=-val
    nums[0]=neg[0]
   result['roe']=dict(field='roe',page=n,statement='主要财务指标',header_text=h,raw_text=tail[:350],
     method='加权平均ROE',raw_unit='%',multiplier=.01,column='年初至报告期末',position=col,
     status='extracted' if abs(val)<=1 else 'manual_review_required',issue=None if abs(val)<=1 else '极端ROE',
     raw_value=nums[col],normalized_value=val)
   break
  if 'roe' in result:break
 result.setdefault('roe',dict(field='roe',statement='主要财务指标',status='field_not_found',issue='未确认累计加权ROE'))
 if bad:
  for a in result.values():a.update(status='summary_only',issue='摘要或非完整年报')
 return list(result.values())
if __name__=='__main__':
 for file in sys.stdin:
  file=file.strip()
  items=parse(file)
  ns={a[k] for a in items for k in ('page','table_page') if a.get(k)}
  if items[-1].get('page',0)>1:ns.add(items[-1]['page']-1)
  if ns:print(file,*sorted(ns),flush=True)
