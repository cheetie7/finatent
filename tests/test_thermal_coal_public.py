from datetime import date
import unittest

from data.commodity.thermal_coal_public import _links, _quote


class PublicThermalCoalTests(unittest.TestCase):
    def test_exact_q5500_quote(self):
        html = "<p>价格总结：2025-12-08 沫煤 Q&lt;5500，S&lt;0.6，A&lt;18，V&lt;28，MT&lt;8 山西 价格718元/吨（Q5500，S0.6，MT8）</p>"
        self.assertEqual(_quote(html), (date(2025, 12, 8), 718.0))
        self.assertIsNone(_quote("<p>Q5000价格 680元/吨</p>"))

    def test_only_target_public_articles(self):
        html = '''<a href="https://coal.mysteel.com/m/25120817/ABC123.html">12月8日秦皇岛港动力煤价格行情</a>
                  <a href="https://coal.mysteel.com/a/25120817/ABC123.html">12月8日港口动力煤价格行情</a>'''
        self.assertEqual(_links(html), ["https://coal.mysteel.com/m/25120817/ABC123.html"])
