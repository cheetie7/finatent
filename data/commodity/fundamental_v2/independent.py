from pathlib import Path
from decimal import Decimal
import re
v=Path(__file__).parent
labels=dict(total_assets='资产总计',total_liabilities='负债合计',current_assets='流动资产合计',
 current_liabilities='流动负债合计',monetary_funds='货币资金',revenue='营业收入',
 operating_cost='营业成本',parent_net_profit='归属于母公司(?:所有者|股东)的净利润',roe='加权平均净资产收益率')
def verify(file,x):
 def get(n):
  return (v/'check'/f'{Path(file).stem}-{n}.txt').read_text()
 n=x['page']
 t=get(n)
 f=x['field']
 y=int(Path(file).stem[-6:-2])
 norm=lambda s:re.sub(r'\s','',s)
 if f=='roe':
  h=norm(get(n-1)+t)
  if '报告期' not in h or '上年同期' not in h:return 'roe_header'
  mult=Decimal('.01')
 else:
  h=norm(get(x['table_page']))
  title=x['statement']
  if title not in h and title.replace('合并','合并及公司') not in h:return 'title'
  h=h.split(title)[-1][:300]
  unit=re.search(r'(?:单位[：:为]*|人民币)(?:人民币)?(百万元|万元|千元|元)',h)
  if not unit:return 'unit'
  mult=Decimal(dict(元=1,千元=1000,万元=10000,百万元=1000000)[unit[1]])
  if title=='合并资产负债表':
   ok=re.search(fr'{y}年0?6月30日.*(?:{y-1}年12月31日|{y}年0?1月0?1日)|期末余额期初余额',h)
  else:
   ok=re.search(fr'{y}年(?:半年度|1[-—至]6月|上半年).*{y-1}年',h)
  if '合并及公司' in h:
   ok='合并合并公司公司' in h and re.search(fr'{y}年.*{y-1}年',h) and ('6个月期间' in h if title=='合并利润表' else '12月31日' in h)
  if not ok:return 'period'
 lines=t.splitlines()
 for k,line in enumerate(lines):
  if f=='roe' and norm(line).startswith('加权平均净资') and '收益率' in norm(''.join(lines[k:k+3])):
   pass
  elif f=='parent_net_profit' and '归属于母公司' in norm(line) and '净利' in norm(''.join(lines[k:k+3])).replace(' ','') and '综合收益' not in line:
   pass
  elif not re.match(r'^(?:\d+[.．、]|[一二三四五]+、)?(?:(?:其中|减)[：:])?'+labels[f],norm(''.join(lines[k:k+3]))):continue
  row=' '.join(lines[k:k+4])
  if f=='roe':
   nums=re.findall(r'[-−]?\d+(?:\.\d+)?',row)
   if '%' not in row and '％' not in row:return 'pct'
  else:
   nums=re.findall(r'\(?[-−]?\d[\d,]*(?:\.\d+)?\)?',row)
   nums=[s for s in nums if ',' in s or len(s.split('.')[0])>=4]
  if len(nums)<2:continue
  a,b=nums[:2]
  val=Decimal(a.strip('()').replace(',','').replace('−','-'))*mult
  if a.startswith('(') and f!='operating_cost':val=-val
  if val==Decimal(str(x['normalized_value'])) and (f=='roe' or b==x['comparison']) and mult==Decimal(str(x['multiplier'])):
   return 'ok'
  return 'row:'+row[:90]
 return 'label'
