import httpx

from gateway.platforms import telegram_network


def test_fallback_transport_disables_env_proxy_when_no_proxy_matches(monkeypatch):
    calls = []

    class FakeTransport:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setenv("HTTP_PROXY", "http://192.168.1.110:7890")
    monkeypatch.setenv("HTTPS_PROXY", "http://192.168.1.110:7890")
    monkeypatch.setenv("NO_PROXY", "api.telegram.org,149.154.167.220")
    monkeypatch.delenv("TELEGRAM_PROXY", raising=False)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", FakeTransport)

    telegram_network.TelegramFallbackTransport(["149.154.167.220"])

    assert calls
    assert all(call.get("trust_env") is False for call in calls)
    assert all("proxy" not in call for call in calls)


def test_fallback_transport_uses_explicit_proxy_url(monkeypatch):
    calls = []

    class FakeTransport:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setenv("HTTP_PROXY", "http://192.168.1.110:7890")
    monkeypatch.setenv("NO_PROXY", "api.telegram.org,149.154.167.220")
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", FakeTransport)

    telegram_network.TelegramFallbackTransport(
        ["149.154.167.220"], proxy_url="http://192.168.1.110:7890"
    )

    assert calls
    assert all(str(call.get("proxy")) == "http://192.168.1.110:7890" for call in calls)
    assert all("trust_env" not in call for call in calls)


def test_fallback_transport_skips_env_proxy_when_explicit_none_passed(monkeypatch):
    calls = []

    class FakeTransport:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setenv("HTTP_PROXY", "http://192.168.1.110:7890")
    monkeypatch.setenv("HTTPS_PROXY", "http://192.168.1.110:7890")
    monkeypatch.setenv("NO_PROXY", "api.telegram.org,tgapi.indevs.in,149.154.167.220")
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", FakeTransport)

    telegram_network.TelegramFallbackTransport(["149.154.167.220"], proxy_url=None)

    assert calls
    assert all(call.get("trust_env") is False for call in calls)
    assert all("proxy" not in call for call in calls)
