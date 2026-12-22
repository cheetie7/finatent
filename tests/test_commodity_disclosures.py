import unittest

from data.commodity.disclosures import REPORT_TITLE


class CommodityDisclosureTitleTests(unittest.TestCase):
    def test_common_annual_report_title_variants(self):
        titles = (
            "2024年年度报告",
            "中国神华2024年度报告",
            "600997_开滦股份_2024年_年度报告",
            "紫金矿业集团股份有限公司2024年年报报告",
        )
        for title in titles:
            with self.subTest(title=title):
                self.assertEqual(REPORT_TITLE.search(title).group(1), "2024")

    def test_non_annual_title_is_ignored(self):
        self.assertIsNone(REPORT_TITLE.search("2024年第三季度报告"))
