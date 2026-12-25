"""Email settings and the three ways of sending. No real server is contacted."""
import smtplib
import ssl

import pytest

from recallo.config import Settings
from recallo.services import mail


def settings(**overrides):
    base = dict(supabase_url="http://localhost", supabase_service_key="test", groq_api_key="test",
                gemini_api_key="test")
    base.update(overrides)
    return Settings(**base)


class FakeSMTP:
    """Records what the code would send to a mail server."""
    calls = []
    contexts = []

    def __init__(self, host, port, timeout=None, context=None):
        self.host, self.port = host, port
        FakeSMTP.calls.append(("connect", host, port))
        FakeSMTP.contexts.append(context)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        FakeSMTP.calls.append(("starttls",))
        FakeSMTP.contexts.append(context)

    def login(self, user, password):
        FakeSMTP.calls.append(("login", user, password))

    def send_message(self, message):
        FakeSMTP.calls.append(("send", message["From"], message["To"], message["Subject"]))


@pytest.fixture()
def fake_smtp(monkeypatch):
    FakeSMTP.calls = []
    FakeSMTP.contexts = []
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSMTP)
    return FakeSMTP


def test_disabled_without_any_provider():
    assert mail.Mailer(settings()).enabled is False


def test_smtp_needs_host_user_and_password():
    assert mail.Mailer(settings(smtp_host="mail.example.com", smtp_user="me@example.com")).enabled is False
    assert mail.Mailer(settings(smtp_host="mail.example.com", smtp_user="me@example.com",
                                smtp_password="pw")).provider() == "smtp"


def test_brevo_is_preferred_over_smtp(monkeypatch):
    sent = []
    monkeypatch.setattr(mail.requests, "post", lambda *a, **k: sent.append(a) or _Ok())
    m = mail.Mailer(settings(brevo_api_key="b", mail_from="from@example.com",
                             smtp_host="mail.example.com", smtp_user="u", smtp_password="p"))
    assert m.provider() == "brevo"
    assert m.send("to@example.com", "Hi", "<p>x</p>") is True
    assert len(sent) == 1


class _Ok:
    def raise_for_status(self):
        return None


def test_smtp_sends_with_starttls_and_webmail_login(fake_smtp):
    m = mail.Mailer(settings(smtp_host="mail.example.com", smtp_port=587, smtp_user="me@example.com",
                             smtp_password="secret", mail_from="Recallo <me@example.com>"))
    assert m.send("student@example.com", "Your result", "<p>8/10</p>") is True
    assert ("connect", "mail.example.com", 587) in fake_smtp.calls
    assert ("starttls",) in fake_smtp.calls
    assert ("login", "me@example.com", "secret") in fake_smtp.calls
    assert ("send", "Recallo <me@example.com>", "student@example.com", "Your result") in fake_smtp.calls


def test_smtp_port_465_uses_ssl_and_no_starttls(fake_smtp):
    m = mail.Mailer(settings(smtp_host="mail.example.com", smtp_port=465, smtp_user="me@example.com",
                             smtp_password="secret"))
    assert m.send("student@example.com", "Hi", "<p>x</p>") is True
    assert ("connect", "mail.example.com", 465) in fake_smtp.calls
    assert ("starttls",) not in fake_smtp.calls


def test_smtp_sender_defaults_to_login_address(fake_smtp):
    m = mail.Mailer(settings(smtp_host="mail.example.com", smtp_user="me@example.com", smtp_password="pw"))
    m.send("student@example.com", "Hi", "<p>x</p>")
    assert ("send", "me@example.com", "student@example.com", "Hi") in fake_smtp.calls


@pytest.mark.parametrize("account", [
    dict(smtp_host="mail.example.com", smtp_port=587, smtp_user="me@example.com", smtp_password="pw"),
    dict(smtp_host="mail.example.com", smtp_port=465, smtp_user="me@example.com", smtp_password="pw"),
    dict(gmail_user="me@gmail.com", gmail_app_password="pw"),
])
def test_the_mail_server_certificate_is_checked(fake_smtp, account):
    assert mail.Mailer(settings(**account)).send("student@example.com", "Hi", "<p>x</p>") is True
    # The last context is the one the password is sent under.
    context = fake_smtp.contexts[-1]
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname


def test_smtp_failure_is_logged_not_raised(monkeypatch):
    class Broken(FakeSMTP):
        def login(self, user, password):
            raise smtplib.SMTPAuthenticationError(535, b"bad password")
    monkeypatch.setattr(smtplib, "SMTP", Broken)
    m = mail.Mailer(settings(smtp_host="mail.example.com", smtp_user="me@example.com", smtp_password="wrong"))
    assert m.send("student@example.com", "Hi", "<p>x</p>") is False


def test_settings_read_smtp_variables_from_environment():
    s = Settings.from_env({"SUPABASE_URL": "http://x", "SUPABASE_SERVICE_ROLE_KEY": "k", "GROQ_API_KEY": "g",
                           "GEMINI_API_KEY": "g", "SMTP_HOST": "mail.example.com", "SMTP_PORT": "465",
                           "SMTP_USER": "me@example.com", "SMTP_PASSWORD": "pw"})
    assert (s.smtp_host, s.smtp_port, s.smtp_user, s.smtp_password) == ("mail.example.com", 465, "me@example.com", "pw")


def test_resend_is_preferred_and_posts_to_its_api(monkeypatch):
    sent = []
    monkeypatch.setattr(mail.requests, "post", lambda *a, **k: sent.append((a, k)) or _Ok())
    m = mail.Mailer(settings(resend_api_key="re_test", mail_from="Recallo <hi@example.com>",
                             brevo_api_key="b", smtp_host="mail.example.com", smtp_user="u", smtp_password="p"))
    assert m.provider() == "resend"
    assert m.send("to@example.com", "Hi", "<p>x</p>") is True
    (args, kwargs), = sent
    assert args == ("https://api.resend.com/emails",)
    assert kwargs["headers"]["Authorization"] == "Bearer re_test"
    assert kwargs["json"] == {"from": "Recallo <hi@example.com>", "to": ["to@example.com"],
                              "subject": "Hi", "html": "<p>x</p>"}


def test_resend_needs_a_verified_sender_address():
    assert mail.Mailer(settings(resend_api_key="re_test")).enabled is False


def test_resend_failure_is_reported_as_not_sent(monkeypatch):
    class Refused:
        def raise_for_status(self):
            raise RuntimeError("403")
    monkeypatch.setattr(mail.requests, "post", lambda *a, **k: Refused())
    m = mail.Mailer(settings(resend_api_key="re_test", mail_from="hi@example.com"))
    assert m.send("to@example.com", "Hi", "<p>x</p>") is False
