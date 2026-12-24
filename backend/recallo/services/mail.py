"""Email through Brevo's web API (works on free hosting) or Gmail SMTP (local)."""
import logging
import smtplib
import threading
from email.message import EmailMessage

import requests

log = logging.getLogger(__name__)


class Mailer:
    def __init__(self, settings):
        self.settings = settings

    @property
    def enabled(self) -> bool:
        s = self.settings
        return bool((s.brevo_api_key and s.mail_from) or (s.gmail_user and s.gmail_app_password))

    def send(self, to: str, subject: str, html: str) -> bool:
        if not self.enabled or not to:
            log.info("Email is not configured, so nothing was sent")
            return False
        try:
            if self.settings.brevo_api_key and self.settings.mail_from:
                self._brevo(to, subject, html)
            else:
                self._gmail(to, subject, html)
            return True
        except Exception as error:
            log.error("Could not send email: %s", type(error).__name__)
            return False

    def send_later(self, to: str, subject: str, html: str) -> None:
        threading.Thread(target=self.send, args=(to, subject, html), daemon=True).start()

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

    def _gmail(self, to, subject, html):
        message = EmailMessage()
        message["From"] = self.settings.gmail_user
        message["To"] = to
        message["Subject"] = subject
        message.set_content("Open this email in an HTML-capable reader.")
        message.add_alternative(html, subtype="html")
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as smtp:
            smtp.starttls()
            smtp.login(self.settings.gmail_user, self.settings.gmail_app_password)
            smtp.send_message(message)
