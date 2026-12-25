"""Email for exam results, reminders and admin invitations. Supabase sends the sign-up and
password reset emails itself.

Four ways to send, tried in this order:
1. Resend's web API (RESEND_API_KEY and MAIL_FROM), for free hosting. MAIL_FROM must be on a domain verified in Resend.
2. Brevo's web API (BREVO_API_KEY and MAIL_FROM), for free hosting.
3. Any SMTP account, such as a personal webmail (SMTP_HOST, SMTP_USER, SMTP_PASSWORD).
4. Gmail SMTP (GMAIL_USER and GMAIL_APP_PASSWORD).
Render's free plan blocks outgoing SMTP, so options 3 and 4 work on your PC only.
"""
import logging
import smtplib
import ssl
import threading
from email.message import EmailMessage

import requests

log = logging.getLogger(__name__)


class Mailer:
    def __init__(self, settings):
        self.settings = settings

    def provider(self) -> str | None:
        s = self.settings
        if s.resend_api_key and s.mail_from:
            return "resend"
        if s.brevo_api_key and s.mail_from:
            return "brevo"
        if s.smtp_host and s.smtp_user and s.smtp_password:
            return "smtp"
        if s.gmail_user and s.gmail_app_password:
            return "gmail"
        return None

    @property
    def enabled(self) -> bool:
        return self.provider() is not None

    def send(self, to: str, subject: str, html: str) -> bool:
        provider = self.provider()
        if provider is None or not to:
            log.info("Email is not configured, so nothing was sent")
            return False
        try:
            if provider == "resend":
                self._resend(to, subject, html)
            elif provider == "brevo":
                self._brevo(to, subject, html)
            elif provider == "smtp":
                self._smtp(to, subject, html)
            else:
                self._gmail(to, subject, html)
            return True
        except Exception as error:
            log.error("Could not send email: %s", type(error).__name__)
            return False

    def send_later(self, to: str, subject: str, html: str) -> None:
        threading.Thread(target=self.send, args=(to, subject, html), daemon=True).start()

    def _resend(self, to, subject, html):
        requests.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {self.settings.resend_api_key}", "User-Agent": "recallo"},
            json={"from": self.settings.mail_from, "to": [to], "subject": subject, "html": html},
            timeout=20,
        ).raise_for_status()

    def _brevo(self, to, subject, html):
        requests.post(
            "https://api.brevo.com/v3/smtp/email",
            headers={"api-key": self.settings.brevo_api_key},
            json={
                "sender": {"name": "Recallo", "email": self.settings.mail_from},
                "to": [{"email": to}],
                "subject": subject,
                "htmlContent": html,
            },
            timeout=20,
        ).raise_for_status()

    def _smtp(self, to, subject, html):
        s = self.settings
        message = _message(s.mail_from or s.smtp_user, to, subject, html)
        # Checks the server's certificate, which smtplib does not do by itself.
        context = ssl.create_default_context()
        if s.smtp_port == 465:
            with smtplib.SMTP_SSL(s.smtp_host, 465, timeout=20, context=context) as smtp:
                smtp.login(s.smtp_user, s.smtp_password)
                smtp.send_message(message)
            return
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=20) as smtp:
            smtp.starttls(context=context)
            smtp.login(s.smtp_user, s.smtp_password)
            smtp.send_message(message)

    def _gmail(self, to, subject, html):
        message = _message(self.settings.gmail_user, to, subject, html)
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(self.settings.gmail_user, self.settings.gmail_app_password)
            smtp.send_message(message)


def _message(sender: str, to: str, subject: str, html: str) -> EmailMessage:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = to
    message["Subject"] = subject
    message.set_content("Open this email in an HTML-capable reader.")
    message.add_alternative(html, subtype="html")
    return message
