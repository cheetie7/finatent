"""Check the 2024 producer pool against dated annual-report passages.

Each anchor is a company-specific statement in the cached official annual report.
The result is a 2025 disclosure-date snapshot, not a historical 2020-2024 pool.
"""
from pathlib import Path
from hashlib import sha256
import re

import pandas as pd
from pypdf import PdfReader

from data.historical.storage import write_parquet


# Keep these specific: a generic industry discussion or ownership of a mining
# service contract is not evidence that the listed group owns production.
EVIDENCE = {
    "000060.SZ": "公司主要生产活动为铜铅锌矿的开采",
    "000426.SZ": "子公司银漫矿业.*主要从事有色金属及贵金属的勘探、采选和销售",
    "000506.SZ": "控股子公司斐济瓦图科拉金矿公司主要从事黄金的勘探、开采",
    "000552.SZ": "公司核心业务为煤炭开采和销售",
    "000571.SZ": "五九集团现有两对在产矿井",
    "000603.SZ": "以上4座矿山均为在产矿山",
    "000630.SZ": "公司是集铜采选、冶炼、加工、贸易为一体",
    "000688.SZ": "公司主要从事有色金属采选及资源循环综合利用业务",
    "000737.SZ": "自有一座矿山铜矿峪矿",
    "000758.SZ": "公司拥有2座在产矿山",
    "000807.SZ": "公司从事的主要业务是铝土矿开采",
    "000878.SZ": "公司在产矿山的铜矿物主要是硫化矿",
    "000933.SZ": "公司拥有煤炭采掘相关的完整生产及配套体系",
    "000937.SZ": "2024年，公司原煤产量",
    "000968.SZ": "对生产的煤层气进行销售",
    "000975.SZ": "上述均为在产矿山企业",
    "000983.SZ": "公司共拥有17座煤矿",
    "001286.SZ": "2024年，公司原煤产量",
    "001337.SZ": "金矿原矿，来源为自有矿山开采",
    "002114.SZ": "自有矿山富乐铅锌矿.*负责铅锌矿的开采",
    "002128.SZ": "公司及控股子公司扎鲁特旗扎哈淖尔煤业有限公司目前煤炭核定产能",
    "002155.SZ": "有色金属矿山的开采、选矿",
    "300139.SZ": "2024年全年共计出矿量",
    "600121.SH": "报告期内，公司实现煤炭产量",
    "600123.SH": "其中生产矿井11个",
    "600157.SH": "15座在产优质焦煤煤矿",
    "600188.SH": "2024年本集团生产商品煤",
    "600338.SH": "公司的主要业务为有色金属矿山采掘和选矿",
    "600348.SH": "公司主要从事煤炭生产、洗选加工、销售",
    "600362.SH": "100%所有权的在产矿山",
    "600395.SH": "公司从事煤炭开采、洗选加工和销售",
    "600397.SH": "公司的主营业务为煤炭采选及经营",
    "600403.SH": "公司主要从事原煤开采",
    "600489.SH": "下属矿山自产和外购的合质金",
    "600490.SH": "南非奥尼金矿.*全年矿石开采量超30万吨",
    "600497.SH": "公司主要从事锌、铅、锗系列产品的采选",
    "600508.SH": "江苏徐州生产基地拥有3对煤炭生产矿井",
    "600546.SH": "原煤产量3,297.89万吨",
    "600547.SH": "公司矿山采用分散采选、集中冶炼的生产模式",
    "600595.SH": "配套煤炭开采、火力发电、炭素等产业",
    "600758.SH": "公司下辖7个煤矿",
    "600759.SH": "主力在产项目马腾油田和克山油田",
    "600777.SH": "公司主业是石油和天然气的勘探、开发及销售",
    "600925.SH": "公司下属生产矿井6对",
    "600961.SH": "公司自有矿山主要产出铅精矿、锌精矿",
    "600971.SH": "公司原煤产量962.08万吨",
    "600985.SH": "公司主营业务为煤炭采掘、洗选加工、销售",
    "600988.SH": "公司拥有并经营7个黄金及多金属矿山",
    "600997.SH": "公司的主要业务包括煤炭开采",
    "601001.SH": "公司现有两座主力矿井",
    "601020.SH": "公司国内拥有扎西康、拉屋和泥堡3座生产型矿山",
    "601069.SH": "公司长期专注于黄金矿山开采与冶炼",
    "601088.SH": "2024年本集团实现商品煤产量",
    "601101.SH": "公司主要生产矿井在内蒙古鄂尔多斯市",
    "601168.SH": "主要矿山包括锡铁山铅锌矿",
    "601212.SH": "本公司的主要业务为铜、锌、铅、金、银等多种有色金属及贵金属的采选",
    "601600.SH": "本公司主要业务包括铝土矿、煤炭等资源的勘探开采",
    "601666.SH": "2024年公司完成原煤产量",
    "601699.SH": "2024年公司原煤产量5757万吨",
    "601857.SH": "本集团原油产量941.8百万桶",
    "601898.SH": "全年完成商品煤产量13,757万吨",
    "601899.SH": "依托矿山开发主业",
    "601918.SH": "公司共有5对生产矿井",
    "603132.SH": "公司主营业务为有色金属的采选及贸易",
    "603979.SH": "其中在产项目4个，产品主要涉及铜",
    "603993.SH": "铜、钴矿石的勘探、开采、提炼、加工和销售",
}

# The stock-basic provider currently returns later short names for these codes.
# Use the short name printed on the 2024 annual report for this dated pool.
REPORT_SHORT_NAMES = {
    "000506.SZ": "中润资源",
    "600397.SH": "安源煤业",
    "600759.SH": "洲际油气",
    "600777.SH": "ST新潮",
}

SUPPLEMENTAL_EVIDENCE = {
    "600595.SH": "2024年12月，广贤工贸新丰煤矿开始复产",
}

NOTES = {
    "000426.SZ": "上市公司为控股型公司；采矿由子公司经营。年报中列有一家2025年初才收购的矿企，不将其算作2024年在营资产。",
    "000807.SZ": "开采对象是铝土矿；AL0 是原铝价格，不能当作铝土矿价格。",
    "000933.SZ": "同时经营煤炭和电解铝；不能把煤炭开采等同于铝土矿开采。",
    "000968.SZ": "开采煤层气，不开采煤炭；商品应归天然气相关。",
    "002128.SZ": "煤炭生产与电解铝并存；开采商品是煤炭。",
    "600490.SH": "南非金矿和刚果（金）铜矿均在报告中披露；铜产品也有外购矿石。",
    "600595.SH": "煤炭开采为铝加工业务的配套环节；报告披露煤矿于2024年12月开始复产，不能归为铝土矿开采。",
    "600759.SH": "哈萨克斯坦在产油田；不能由原油生产推定天然气生产。",
    "603979.SH": "矿山服务与自有资源开发并存；客户矿石不属于公司，4个自有资源项目在产。",
}


def audit_extraction(root: Path) -> dict:
    pool = pd.read_parquet(root / "stock_pool.parquet")
    passages = pd.read_parquet(root / "business_report_passages.parquet")
    if set(pool.ticker) != set(EVIDENCE):
        raise ValueError("Producer pool and annual-report evidence list differ; review changes explicitly")
    source = passages.set_index("ticker")
    rows = []
    for stock in pool.itertuples(index=False):
        report = source.loc[stock.ticker]
        if isinstance(report, pd.DataFrame):
            raise ValueError(f"Multiple report passages for {stock.ticker}")
        if report.report_year != 2024 or report.pdf_sha256 != stock.evidence_sha256:
            raise ValueError(f"Report year or SHA mismatch: {stock.ticker}")
        passage = re.sub(r"\s+", "", report.passage)
        match = re.search(EVIDENCE[stock.ticker], passage)
        if not match:
            raise ValueError(f"Evidence phrase absent: {stock.ticker}")
        pdf = root / "raw" / "cninfo" / "annual_pdf" / f"{stock.ticker}_2024.pdf"
        if sha256(pdf.read_bytes()).hexdigest() != report.pdf_sha256:
            raise ValueError(f"Cached annual report SHA mismatch: {stock.ticker}")
        reader = PdfReader(str(pdf))
        page_number = None
        first = max(0, int(report.page_number) - 2)
        for page_index in range(first, min(len(reader.pages), first + 8)):
            page_text = re.sub(r"\s+", "", reader.pages[page_index].extract_text() or "")
            if re.search(EVIDENCE[stock.ticker], page_text):
                page_number = page_index + 1
                break
        if page_number is None:
            raise ValueError(f"Evidence not found on nearby PDF pages: {stock.ticker}")
        supplemental_excerpt = None
        supplemental_page = None
        if stock.ticker in SUPPLEMENTAL_EVIDENCE:
            for page_index in range(len(reader.pages)):
                page_text = re.sub(r"\s+", "", reader.pages[page_index].extract_text() or "")
                extra = re.search(SUPPLEMENTAL_EVIDENCE[stock.ticker], page_text)
                if extra:
                    supplemental_excerpt = page_text[max(0, extra.start() - 35):extra.end() + 25]
                    supplemental_page = page_index + 1
                    break
            if supplemental_page is None:
                raise ValueError(f"Supplemental production evidence missing: {stock.ticker}")
        rows.append({
            "ticker": stock.ticker, "name": stock.name,
            "current_source_name": stock.current_source_name,
            "audit_status": "confirmed_2024_extraction",
            "business_position": stock.business_position,
            "evidence_excerpt": passage[max(0, match.start() - 25):match.end() + 40],
            "note": NOTES.get(stock.ticker),
            "report_year": 2024,
            "evidence_available_date": stock.evidence_available_date,
            "evidence_url": report.pdf_url,
            "evidence_pdf_page": page_number,
            "supplemental_evidence_excerpt": supplemental_excerpt,
            "supplemental_evidence_pdf_page": supplemental_page,
            "evidence_sha256": report.pdf_sha256,
        })
    audit = pd.DataFrame(rows)
    write_parquet(audit, root / "extraction_audit_2024.parquet")
    audit.to_csv(root / "extraction_audit_2024.csv", index=False, encoding="utf-8-sig")
    return {"reviewed": len(audit), "confirmed_2024_extraction": len(audit),
            "noted_special_cases": len(NOTES)}
