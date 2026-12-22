import unittest
from unittest.mock import patch, Mock

from data.commodity.fundamental_h1 import parse_pages
from data.commodity.fundamental_h1_pilot import compare
from data.commodity import fundamental_quarterly_verify as legacy


def parse(*texts):
    return {item["field"]: item for item in parse_pages(texts, 2024)}


BS = "合并资产负债表\n单位：元\n项目 附注 期末余额 期初余额\n"
PL = "合并利润表\n单位：千元\n项目 2024年半年度 2023年半年度\n"


class H1Test(unittest.TestCase):
    def test_boundaries(self):
        for end in ("母公司资产负债表", "财务报表附注", "合并现金流量表"):
            d = parse(BS + "货币资金 1 2,345 1,234", "资产总计 3,456 2,345\n" + end + "\n负债合计 777 333")
            self.assertEqual(d["monetary_funds"]["normalized_value"], 2345)
            self.assertEqual(d["total_assets"]["page"], 2)
            self.assertEqual(d["total_liabilities"]["status"], "field_not_found")

    def test_note_or_missing_column(self):
        for line in ("货币资金 1 100,000", "货币资金 120,000", "货币资金 - 900"):
            self.assertEqual(parse(BS + line)["monetary_funds"]["status"], "column_ambiguous")

    def test_units(self):
        for unit, multiplier in (("元", 1), ("千元", 1000), ("万元", 10000), ("百万元", 1000000)):
            d = parse(PL.replace("千元", unit) + "减：营业成本 51 1,234 3,456")
            self.assertEqual(d["operating_cost"]["normalized_value"], 1234 * multiplier)
        d = parse(PL.replace("单位：千元", "") + "营业收入 100 200")
        self.assertEqual(d["revenue"]["status"], "unit_unknown")
        self.assertNotIn("normalized_value", d["revenue"])

    def test_reversed_period(self):
        d = parse(BS.replace("期末余额 期初余额", "期初余额 期末余额") + "资产总计 1234 4321")
        self.assertEqual(d["total_assets"]["status"], "column_ambiguous")

    def test_split_labels(self):
        d = parse(PL + "其中：营业成\n本 123 234\n归属于母公司股东\n的净利润 120 130")
        self.assertEqual(d["operating_cost"]["normalized_value"], 123000)
        self.assertEqual(d["parent_net_profit"]["normalized_value"], 120000)

    def test_dual_scope(self):
        head = "合并及公司利润表\n人民币百万元\n2024年半年度 2023年半年度 "
        text = head + "2024年半年度 2023年半年度\n合并 合并 公司 公司\n营业收入 42 1000 2000 3000 4000"
        self.assertEqual(parse(text)["revenue"]["normalized_value"], 1000000000)
        self.assertEqual(parse(text.replace("合并 合并 公司 公司", "公司 公司 合并 合并"))["revenue"]["status"], "column_ambiguous")

    def test_roe(self):
        text = "主要财务指标 本报告期 上年同期\n加权平均净资产收益率（%） -328.34 -23.74"
        item = parse(text)["roe"]
        compare(item, None)
        self.assertEqual(item["normalized_value"], -3.2834)
        self.assertEqual(item["status"], "manual_review_required")
        self.assertEqual(item["comparison_status"], "vendor_missing")
        self.assertEqual(parse(text, text)["roe"]["status"], "statement_ambiguous")

    def test_mismatch(self):
        item = parse(PL + "营业收入 111 222")["revenue"]
        compare(item, 222000)
        self.assertEqual(item["status"], "value_differs")
        self.assertEqual(item["normalized_value"], 111000)

    def test_legacy_quarters(self):
        with patch.object(legacy, "PdfReader") as reader:
            reader.return_value.pages = [Mock(extract_text=lambda: BS + "货币资金 2222 3333")]
            for quarter in (1, 3):
                self.assertEqual(legacy._statement("fixture", quarter)["cash"]["original_value"], 2222)
            self.assertEqual(legacy._statement("fixture", 2), {})

    def test_duplicate_and_missing_table(self):
        self.assertEqual(parse("母公司利润表\n营业收入 1234 2345")["revenue"]["status"], "table_not_found")
        d = parse(PL + "营业收入 1234 2345\n营业收入 2222 1111")
        self.assertEqual(d["revenue"]["status"], "statement_ambiguous")
        self.assertIsNone(d["revenue"]["normalized_value"])

    def test_column_units_and_roe_ambiguity(self):
        text = "合并利润表\n本期金额（万元） 上年同期金额（万元）\n营业成本 1200 2000"
        self.assertEqual(parse(text)["operating_cost"]["normalized_value"], 12000000)
        text = "本报告期 上年同期\n加权平均净资产收益率 1.25% 4.32%"
        self.assertEqual(parse(text)["roe"]["normalized_value"], 0.0125)
        self.assertEqual(parse("上年同期 本报告期\n加权平均净资产收益率 1% 2%")["roe"]["status"],
                         "column_ambiguous")
