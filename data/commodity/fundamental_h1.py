"""Read-only H1 evidence extraction. No vendor values enter the parser."""
import re
from decimal import Decimal

from pypdf import PdfReader

BALANCE = {"total_assets": "资产总计", "total_liabilities": "负债合计",
           "current_assets": "流动资产合计", "current_liabilities": "流动负债合计",
           "monetary_funds": "货币资金"}
INCOME = {"revenue": "营业收入", "operating_cost": "营业成本",
          "parent_net_profit": r"归属于母公司(?:所有者|股东)的净利润"}
TABLES = {"资产负债表": BALANCE, "利润表": INCOME}
SCALE = {"元": 1, "千元": 1000, "万元": 10000, "百万元": 1000000}
TITLE = re.compile(r"(?:\d+[、.．])?(?:[截至年月日止个期间未经审计\d]+)?(合并(?:及公司)?|母公司|公司)?"
                   r"(资产负债表|利润表|现金流量表|(?:所有者|股东)权益变动表)(?:[（(]续[）)])?")
NUMBER = r"(?:\(\d[\d,]*(?:\.\d+)?\)|[-−]?\d[\d,]*(?:\.\d+)?|[-—])"


def compact(text):
    return re.sub(r"\s+", "", text)


def sections(pages):
    """Split before joining rows. Some PDFs emit the title after the table."""
    active = None
    for page, lines in enumerate(pages, 1):
        if not lines:
            active = None
            continue
        markers = []
        for n, line in enumerate(lines):
            label = compact(line)
            title = TITLE.fullmatch(label)
            if title or re.match(r"^(?:[一二三四五六七八九十]+、)?(?:合并)?(?:财务报表附注|财务报表项目注释|报表项目注释|附注[:：]|附注$|附注[一二三四五六七八九十]+[、:：])", label):
                markers.append((n, title))
        if len(markers) == 1 and markers[0][1] and markers[0][0] >= len(lines) - 6:
            if len(lines) > 12 and any("单位" in line for line in lines[:12]) and not any(
                    "单位" in line for line in lines[markers[0][0]:]):
                markers[0] = (0, markers[0][1])
        start = 0
        for n, title in markers:
            if active and n > start and page - active[2] <= 4:
                yield active, page, lines[start:n]
            active = None
            if title and title[1] in ("合并", "合并及公司") and title[2] in TABLES:
                active = (title[2], title[1], page, title[0])
            start = n
        if active and page - active[2] <= 4:
            yield active, page, lines[start:]
        else:
            active = None


def header(lines, kind, scope, year):
    head = []
    for line in lines[:24]:
        if re.match(r"流动资产[：:]?$|货币资金|(?:一、)?营业(?:总)?收入|流动负债[：:]?$", compact(line)):
            break
        head.append(line)
    text = compact("".join(head))
    units = set(re.findall(r"(?:单位[为:：]*人民币|单位[为:：]*|人民币|[（(])(百万元|万元|千元|元)", text))
    unit = next(iter(units)) if len(units) == 1 else None
    text = re.sub(r"[（(](?:人民币)?(?:百万元|万元|千元|元)[）)]", "", text)
    suffix = r"年0?6月30日" if kind == "资产负债表" else r"年(?:半年度|上半年|1[-—至]6月|6月30日止6个月期间)"
    prior = r"年12月31日" if kind == "资产负债表" else suffix
    pair = f"{year}{suffix}(?:截至)?{year-1}{prior}"
    if kind == "资产负债表":
        pair = f"{year}{suffix}(?:{year-1}{prior}|{year}年0?1月0?1日)"
    columns = 0
    if scope != "合并及公司" and ("合并合并公司公司" in text or len(re.findall(pair, text)) > 1):
        columns = 0
    elif scope == "合并及公司":
        if re.search(pair + "(?:截至)?" + pair, text) and "合并合并公司公司" in text:
            columns = 4
    elif re.search(pair, text) or re.search(
            r"(?:报告)?期末余额(?:上年度期末|上年末|期初)余额" if kind == "资产负债表"
            else r"本期(?:金额|累计数)上年同期(?:金额|累计数)", text):
        columns = 2
    return dict(header_text="\n".join(head), raw_unit=unit, multiplier=SCALE.get(unit),
                column_count=columns, column="合并期末" if kind == "资产负债表" else "合并本期累计")


def rows(lines, label):
    pattern = re.compile(r"^(?:\d+[.、．]|[一二三四五六七八九十]+、)?(?:其中|减)?[：:]?" + label +
                         r"(?:[（(]净亏损以[^）)]*[）)])?$")
    for n, line in enumerate(lines):
        if not re.match(r"^(?:\d+[.、．]|[一二三四五六七八九十]+、)?(?:其中|减|归|货|流|资|负|营)", compact(line)):
            continue
        for size in range(1, min(4, len(lines)-n)+1):
            raw = "\n".join(lines[n:n+size])
            parts = raw.split()
            for k in range(len(parts)-1, 0, -1):
                if pattern.fullmatch("".join(parts[:k])) and not parts[k].startswith(("（净亏损", "(净亏损")):
                    yield raw, parts[k:]
                    break
            else:
                continue
            break


def amount(tokens, evidence):
    count = evidence["column_count"]
    if not count:
        evidence["column"] = None
        return dict(status="column_ambiguous", issue="未确认当期及比较期表头")
    if len(tokens) == count + 1 and re.fullmatch(r"(?:附注)?(?:[一二三四五六七八九十]+[、.．]?)?\d{1,3}", tokens[0]):
        evidence["note_number"] = tokens[0]
        tokens = tokens[1:]
    if len(tokens) != count or not all(re.fullmatch(NUMBER, x) for x in tokens) or tokens[0] in ("-", "—"):
        return dict(status="column_ambiguous", issue="列数、附注或空白占位不明确")
    if "note_number" not in evidence and re.fullmatch(r"\d{1,3}", tokens[0]) and (
            "附注" in evidence["header_text"] or evidence["field"] == "monetary_funds"):
        return dict(status="column_ambiguous", issue="首数可能是附注编号")
    evidence.update(raw_value=tokens[0], comparison=tokens[1])
    if not evidence["multiplier"]:
        return dict(status="unit_unknown", issue="无唯一明确金额单位")
    value = Decimal(tokens[0].strip("()").replace(",", "").replace("−", "-"))
    if tokens[0].startswith("("):
        value = -value
    if evidence["field"] == "operating_cost" and value < 0 and "减" in evidence["raw_text"]:
        evidence["issue"] = "减项以负数列示，按成本正额比较，保留原符号"
        value = -value
    return dict(normalized_value=float(value * evidence["multiplier"]), status="extracted")


def roe(pages):
    candidates = []
    basis = "主要财务指标（未分准则）"
    header_line = None
    for page, lines in enumerate(pages[:20], 1):
        for n, line in enumerate(lines):
            text = compact(line)
            if "按中国企业会计准则" in text or "按国际财务报告会计准则" in text:
                basis = line
                header_line = None
            if re.match(r"^(?:主要财务指标|主要会计数据|项目)?本?报告期(?!比|末)", text) and "上年同期" in compact("".join(lines[n:n+3])):
                header_line = (page, "\n".join(lines[n:n+3]))
            if not text.startswith("加权平均净"):
                continue
            for size in (1, 2, 3):
                raw = "\n".join(lines[n:n+size])
                match = re.match(r"^加权平均净资产收益率([（(][%％][）)])?\s*([-−]?\d+(?:\.\d+)?)([%％]?)(?=\s|$)",
                                 raw.replace("\n", "").strip())
                if match:
                    break
            if not match:
                continue
            item = dict(page=page, raw_text=raw, raw_value=match[2]+match[3], basis=basis,
                        column="本报告期", method="摘要加权平均，排除扣非", raw_unit=match[1] or match[3],
                        header_text=header_line[1] if header_line else None, multiplier=0.01)
            if not header_line or page-header_line[0] > 1:
                item.update(status="column_ambiguous", issue="未见报告期表头")
            elif not item["raw_unit"]:
                item.update(status="unit_unknown", issue="未见百分号")
            else:
                value = float(Decimal(match[2].replace("−", "-")) / 100)
                item.update(normalized_value=value, status="extracted")
                if abs(value) > 1:
                    item.update(status="manual_review_required", issue="ROE 绝对值超过 100%")
            candidates.append(item)
    if not candidates:
        return dict(status="field_not_found", issue="摘要未找到加权平均 ROE")
    if len(candidates) > 1:
        return dict(status="statement_ambiguous", issue=str(candidates))
    return candidates[0]


def parse_pages(texts, year):
    pages = [[line.strip() for line in text.splitlines() if line.strip()] for text in texts]
    result = {}
    for (kind, scope, start, title), page, lines in sections(pages):
        fields = TABLES[kind]
        if page == start:
            meta = header(lines, kind, scope, year)
            meta.update(table_page=start, title=title)
        if kind == "资产负债表" and "调整数" in compact(meta["header_text"]) and not meta["column_count"]:
            continue
        for field, label in fields.items():
            result.setdefault(field, dict(status="field_not_found", table_page=start, issue="合并表内未找到字段"))
            for raw, tokens in rows(lines, label):
                item = dict(meta, field=field, page=page, raw_text=raw, method="合并表限定行匹配")
                item.update(amount(tokens, item))
                if result[field].get("raw_text"):
                    result[field].update(status="statement_ambiguous", normalized_value=None, issue="存在多个候选行")
                else:
                    result[field] = item
    for kind, fields in TABLES.items():
        for field in fields:
            result.setdefault(field, dict(status="table_not_found", issue="未定位可读合并表，需查看原件"))
            result[field].update(field=field, statement="合并"+kind)
    result["roe"] = dict(roe(pages), field="roe", statement="主要财务指标")
    return list(result.values())


def parse_pdf(path, year):
    try:
        texts = [page.extract_text() or "" for page in PdfReader(path).pages]
    except Exception as error:
        return [dict(item, status="parse_error", issue=f"{type(error).__name__}: {error}")
                for item in parse_pages([], year)]
    return parse_pages(texts, year)
