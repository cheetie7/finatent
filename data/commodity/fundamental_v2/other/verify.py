from parse import *
from decimal import Decimal
labels=dict(total_assets='资产总计',total_liabilities='负债合计',current_assets='流动资产合计',current_liabilities='流动负债合计',monetary_funds='货币资金',revenue='营业收入',operating_cost='营业成本',parent_net_profit='归属于母公司',roe='加权平均净资')
def verify(file,x):
 stem=Path(file).stem
 y=int(stem[10:14])
 kind=stem[14:] or 'FY'
 def get(n):return (w/'check'/f'{stem}-{n}.txt').read_text()
 n=x['page']
 f=x['field']
 lines=get(n).splitlines()
 if f=='roe':
  h=compact((get(n-1) if n>1 else '')+get(n))
  if kind=='FY' and not (str(y) in h and str(y-1) in h):return 'year'
  if kind=='Q3':
   if not re.search('年初[至到]报告期',h):return 'cumulative'
   if x['position']==2 and (not re.search('本报告期(?!末)',h) or '上年初至上年报告' in h):return 'quarter'
   if x['position']==0 and '上年初至上年报告' not in h:return 'prior'
  if kind=='Q1' and not re.search('报告期|本期',h):return 'report'
  for k,line in enumerate(lines):
   if not compact(line).startswith(labels[f]):continue
   text=' '.join(lines[k:k+3])
   if not re.search('[%％]',text) or '收益率' not in compact(text):continue
   nums=re.findall(r'[-−]?\d+(?:\.\d+)?',text)
   if x['position']==0 and re.search(r'[(（]\s*\d+(?:\.\d+)?\s*[)）]',text.split('收益率')[-1].strip(' （%）')[:10]):nums[0]='-'+nums[0]
   if len(nums)>x['position'] and abs(float(nums[x['position']].replace('−','-'))/100-x['normalized_value'])<1e-10:return 'ok'
  return 'roe_row'
 h=compact(get(x['table_page']))
 if x['statement']=='合并资产负债表':
  if '合并资产负债表' not in h:return 'title'
  h=h.split('合并资产负债表',1)[1][:280]
  date={'Q1':'3月31日','Q3':'9月30日','FY':'12月31日'}[kind]
  if not re.search(fr'{y}年0?{date}.*(?:{y-1}年12月31日|{y}年0?1月0?1日)|期末余额(?:期初|年初|上年度末|上年年末)余额',h):return 'date'
 else:
  heading=re.search('合并(?:年初[到至]报告期期?末)?利润表',h)
  if not heading:return 'title'
  h=h[heading.start():heading.start()+290]
  if kind=='Q3' and not re.search('年初[到至]报告期|1[-—至]9月|前三季度',h):return 'quarter'
  if not (str(y) in h and str(y-1) in h or '本期发生额上期发生额' in h):return 'date'
 unit=re.search(r'(?:单位[：:为]*|人民币)(?:人民币)?(百万元|万元|千元|元)',h)
 if not unit:return 'unit'
 mult=dict(元=1,千元=1000,万元=10000,百万元=1000000)[unit[1]]
 if mult!=x['multiplier']:return 'scale'
 for k,line in enumerate(lines):
  if not re.match(r'^(?:\d+[.．、]|[一二三四五]+、)?(?:(?:其中|减)[：:])?'+labels[f],compact(line)):continue
  row=' '.join(lines[k:k+4])
  if f=='parent_net_profit' and '净利' not in compact(row):continue
  nums=re.findall(r'\(?[-−]?\d[\d,]*(?:\.\d+)?\)?',row)
  nums=[s for s in nums if ',' in s or len(s.split('.')[0])>=4]
  if len(nums)<2:continue
  if x.get('position')==2:
   if h.count('7-9月')!=2 or h.count('1-9月')<2 or len(nums)<4:return 'quarter'
   nums=nums[2:]
  a,b=nums[:2]
  val=Decimal(a.strip('()').replace(',','').replace('−','-'))*mult
  if a.startswith('(') and f!='operating_cost':val=-val
  if val==Decimal(str(x['normalized_value'])) and b==x['comparison']:return 'ok'
  return 'row'
 return 'label'
if __name__=='__main__':
 for f in w.glob('*.pilot'):
  count=0
  for p in f.read_text().splitlines():
   a=parse(p)
   status=[(x['field'],verify(p,x) if x['status']=='extracted' else x['status']) for x in a]
   print(Path(p).stem,[(k,s) for k,s in status if s!='ok'])
   count+=sum(s=='ok' for k,s in status)
  print(f.name,count)
