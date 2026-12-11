from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from common_lib.config.main_config import MainConfig
from common_lib.connectors.tradingedge import dexgex
from common_lib.flow import extract


def test_main_config_has_no_hardcoded_te_credentials():
    """MainConfig must not embed hardcoded TradingEdge email, password, or passcode defaults."""
    assert MainConfig.model_fields["te_email"].default is None
    assert MainConfig.model_fields["te_pass"].default is None
    assert MainConfig.model_fields["te_flow_passcode"].default is None


def test_dexgex_fails_closed_when_te_credentials_missing():
    """get_authenticated_session must return None and never fall back to hardcoded credentials."""
    dexgex._cached_session = None
    dexgex._last_auth_time = 0.0
    cfg = MagicMock(spec=MainConfig)
    cfg.te_email = None
    cfg.te_pass = None
    cfg.te_user_agent = "TestAgent"
    cfg.te_login_gate = "https://tools.tradingedge.club/login"

    with patch("common_lib.connectors.tradingedge.dexgex.requests.Session") as mock_sess_cls:
        sess = dexgex.get_authenticated_session(cfg, force_refresh=True)
        assert sess is None
        mock_sess_cls.return_value.post.assert_not_called()


def test_flow_extract_fails_closed_when_passcode_missing():
    """get_authenticated_flow_session must raise RuntimeError if TE_FLOW_PASSCODE is missing."""
    cfg = MagicMock(spec=MainConfig)
    cfg.te_flow_passcode = None
    cfg.te_user_agent = "TestAgent"
    cfg.te_option_login_gate = "https://flow.tradingedge.club/Login.aspx"

    with pytest.raises(RuntimeError, match="TE_FLOW_PASSCODE"):
        extract.get_authenticated_flow_session(cfg)


def test_source_files_contain_no_hardcoded_te_secrets():
    """Source files must not contain literal TradingEdge email or password strings."""
    root = Path(__file__).resolve().parents[1] / "common_lib"
    targets = [
        root / "config" / "main_config.py",
        root / "connectors" / "tradingedge" / "dexgex.py",
        root / "flow" / "extract.py",
    ]
    forbidden = ["rachard.vo@gmail.com", "4354GoGo!!", "GoWithTheFlow"]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for secret in forbidden:
            assert secret not in text, f"Found hardcoded credential {secret!r} in {path.name}"
