from datetime import date
from common_lib.flow.extract import parse_html_oi_tables
from common_lib.flow.transform import transform_oi_change_records


SAMPLE_HTML = """
<html><body>
<table>
  <tr><th colspan="6">Large OI Increase 2</th></tr>
  <tr><th>Ticker</th><th>Strike</th><th>Exp</th><th>IOI</th><th>Daily %</th><th>Overall %</th></tr>
  <tr><td>NVDA</td><td>150.00 (5 %)</td><td>1/16/26</td><td>12,500</td><td>+45%</td><td>120%</td></tr>
</table>
<table>
  <tr><th colspan="6">Large OI Decrease 1</th></tr>
  <tr><th>Ticker</th><th>Strike</th><th>Exp</th><th>IOI</th><th>Daily %</th><th>Overall %</th></tr>
  <tr><td>SPY</td><td>590.00 (-1 %)</td><td>12/19/25</td><td>-4,200</td><td>-18%</td><td>35%</td></tr>
</table>
</body></html>
"""


def test_parse_and_transform_oi_tables():
    raw = parse_html_oi_tables(SAMPLE_HTML, trade_date=date(2026, 12, 14))
    assert len(raw) == 2
    assert raw[0]["direction"] == "INCREASE"
    assert raw[0]["symbol"] == "NVDA"
    assert raw[1]["direction"] == "DECREASE"
    assert raw[1]["symbol"] == "SPY"

    df = transform_oi_change_records(raw)
    assert len(df) == 2
    assert set(df["direction"]) == {"INCREASE", "DECREASE"}
    assert df.iloc[0]["ioi"] == 12500
    assert df.iloc[0]["daily_pct"] == 45.0
    assert df.iloc[1]["ioi"] == -4200
    assert df.iloc[1]["strike_otm_pct"] == -1.0
