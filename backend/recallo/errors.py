"""Errors that are safe to show to the person using the app."""
import logging

from flask import jsonify
from werkzeug.exceptions import HTTPException

log = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def register_error_handlers(app):
    @app.errorhandler(ApiError)
    def api_error(error):
        body = {"error": error.message}
        if getattr(error, "retry_after", None):
            body["retry_after"] = error.retry_after
        return jsonify(body), error.status

    @app.errorhandler(HTTPException)
    def http_error(error):
        message = "That file is too large. The limit is 5 MB." if error.code == 413 else error.description
        return jsonify({"error": message}), error.code

    @app.errorhandler(Exception)
    def unexpected(error):
        log.exception("Unhandled error")
        return jsonify({"error": "Something went wrong on our side. Please try again."}), 500
