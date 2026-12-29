from datetime import date
from unittest.mock import MagicMock, patch

from common_lib.flow import extract, runner


SAMPLE_DEFAULT_HTML = """
<html>
  <body>
    <div aria-label="Date selection" class="btn-group" role="group">
      <button class="btn" type="button"><a href="?Date=2026-12-24">&lt;</a></button>
      <button class="btn form-control" type="button">Dec 28 2026</button>
      <button class="btn" type="button"><a class="disabled">&gt;</a></button>
    </div>
    <table>
      <tr><th>Large OI Increase 1</th><th>Ticker</th><th>Strike</th><th>Exp</th><th>IOI</th><th>Daily %</th><th>Overall %</th></tr>
      <tr><td>MSTR</td><td>62.00</td><td>12/31/26</td><td>844</td><td>657%</td><td>821%</td></tr>
    </table>
    <table>
      <tr><th>Large OI Decrease 1</th><th>Ticker</th><th>Strike</th><th>Exp</th><th>IOI</th><th>Daily %</th><th>Overall %</th></tr>
      <tr><td>HUM</td><td>190.00</td><td>1/15/27</td><td>541</td><td>100%</td><td>100%</td></tr>
    </table>
  </body>
</html>
"""


def test_parse_html_oi_tables_uses_page_session_date():
    records = extract.parse_html_oi_tables(SAMPLE_DEFAULT_HTML)
    assert len(records) == 2
    assert all(r["trade_date"] == "2026-12-28" for r in records), (
        f"Expected authentic page date '2026-12-28', got {[r['trade_date'] for r in records]}"
    )


def test_extract_oi_changes_requests_explicit_date_query_param():
    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.url = "https://flow.tradingedge.club/default.aspx?Date=2026-12-22"
    mock_resp.text = SAMPLE_DEFAULT_HTML
    mock_session.get.return_value = mock_resp

    cfg = MagicMock()
    extract.extract_oi_changes(cfg, session=mock_session, trade_date=date(2026, 12, 22))

    called_url = mock_session.get.call_args[0][0]
    assert called_url == "https://flow.tradingedge.club/default.aspx?Date=2026-12-22", (
        f"Expected Date query param in URL, got {called_url}"
    )


@patch("common_lib.flow.runner.load")
@patch("common_lib.flow.runner.transform")
@patch("common_lib.flow.runner.extract")
def test_runner_syncs_oi_changes_even_when_no_new_symbol_flow(mock_extract, mock_transform, mock_load):
    mock_load.get_latest_recorded_date.return_value = date(2026, 12, 28)
    mock_extract.get_authenticated_flow_session.return_value = MagicMock()
    mock_extract.extract_all_displayed_symbols.return_value = ["SPY"]
    mock_extract.extract_flow_for_symbol.return_value = []
    mock_extract.extract_oi_changes.return_value = [
        {"trade_date": "2026-12-28", "direction": "INCREASE", "symbol": "MSTR", "strike": "62.00", "exp": "12/31/26", "ioi": "844", "daily_pct": "657%", "overall_pct": "821%"}
    ]
    mock_transform.transform_oi_change_records.return_value = MagicMock(empty=False)
    mock_load.run_oi_changes.return_value = 1

    rows = runner.run_daily_incremental(config=MagicMock())

    assert rows == 0
    assert mock_extract.extract_oi_changes.call_count == 1, "OI changes sync was skipped on zero-new-flow run"
    assert mock_load.run_oi_changes.call_count == 1
