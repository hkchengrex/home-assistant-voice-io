"""Same-origin HTTP routes for the local response workspace (``/api/responses/...``).

A thin layer over ``ResponseStudio``: every POST body is the dict its method takes,
and a successful POST answers ``{"ok": true}`` plus that method's extra fields.
"""

from http import HTTPStatus
import json
import logging
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger(__name__)

AUDIO_UPLOAD_LIMIT = 10 * 1024 * 1024
JSON_LIMIT = 65536
POST_ACTIONS = frozenset({
    "phrases", "archive", "reference-audio", "references", "controls", "generate", "cancel",
    "review", "rate", "recheck", "checker", "publish", "unpublish",
})


def _send_no_content(handler):
    handler.send_response(HTTPStatus.NO_CONTENT)
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()


def _since(handler):
    values = parse_qs(urlparse(handler.path).query).get("since")
    if not values:
        return None
    try:
        return int(values[-1])
    except ValueError:
        raise ValueError("since must be a revision number") from None


def _get(handler, studio, action):
    if action == "state":
        state = studio.snapshot(_since(handler))
        if state is None:
            _send_no_content(handler)
        else:
            handler._send_json(HTTPStatus.OK, state)
    elif action.startswith("audio/"):
        handler._send_wav(studio.audio_path(action[len("audio/"):]).read_bytes())
    elif action.startswith("reference-audio/"):
        handler._send_wav(studio.reference_audio_path(action[len("reference-audio/"):]).read_bytes())
    else:
        handler._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown response route"})


def _post(handler, studio, action, body):
    """(status, extra fields) for one of POST_ACTIONS."""
    if action == "reference-audio":
        return HTTPStatus.OK, studio.add_reference(body, "", "")
    if handler.headers.get_content_type() != "application/json":
        raise ValueError("Use a JSON request")
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("Use a JSON object")
    if action == "phrases":
        return HTTPStatus.OK, studio.save_phrase(payload)
    if action == "archive":
        return HTTPStatus.OK, studio.archive_phrase(payload.get("id"), payload.get("archived"))
    if action == "references":
        return HTTPStatus.OK, studio.update_reference(payload)
    if action == "controls":
        return HTTPStatus.OK, studio.save_controls(payload.get("controls"))
    if action == "generate":
        return HTTPStatus.ACCEPTED, {"job": studio.generate(payload)}
    if action == "cancel":
        return HTTPStatus.OK, {"job": studio.cancel(payload.get("job_id"))}
    if action == "review":
        return HTTPStatus.OK, studio.review(payload)
    if action == "rate":
        return HTTPStatus.OK, studio.rate(payload)
    if action == "recheck":
        return HTTPStatus.OK, studio.recheck(payload)
    if action == "checker":
        return HTTPStatus.OK, studio.set_checker(payload)
    if action in {"publish", "unpublish"}:
        result = studio.publish(payload) if action == "publish" else studio.unpublish(payload.get("id"))
        # The live listener preloads responses, so refresh it explicitly.
        return HTTPStatus.OK, {**result, **handler.server.update_managed_listener()}
    raise AssertionError(action)


def handle_response_request(handler, path, method):
    if not path.startswith("/api/responses/"):
        return False
    host = handler.headers.get("Host", "")
    allowed = {"localhost", "127.0.0.1", "::1", handler.server.server_address[0], handler.connection.getsockname()[0]}
    origin = handler.headers.get("Origin")
    try:
        hostname = urlparse("http://" + host).hostname
        valid_origin = not origin or urlparse(origin).netloc == host
    except ValueError:
        hostname, valid_origin = None, False
    if hostname not in allowed or not valid_origin:
        handler._send_json(HTTPStatus.FORBIDDEN, {"error": "Open this workspace directly from its local Studio address"})
        return True
    if method != "GET" and handler.headers.get("X-Voice-IO") != "response-studio":
        handler._send_json(HTTPStatus.FORBIDDEN, {"error": "This action requires the Studio interface"})
        return True
    action = path[len("/api/responses/"):]
    try:
        studio = handler.server.response_workspace()
        if method == "GET":
            _get(handler, studio, action)
            return True
        if method != "POST":
            handler._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Unsupported method"})
            return True
        size = int(handler.headers.get("Content-Length", "0"))
        # Unknown actions may be old audio uploads; their bodies are read before the 404.
        limit = JSON_LIMIT if action in POST_ACTIONS and action != "reference-audio" else AUDIO_UPLOAD_LIMIT
        if not 0 < size <= limit:
            raise ValueError("Request is empty or too large")
        body = handler.rfile.read(size)
        if len(body) != size:
            raise ValueError("Incomplete request")
        if action not in POST_ACTIONS:
            handler._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown response action"})
            return True
        status, extra = _post(handler, studio, action, body)
        handler._send_json(status, {"ok": True, **extra})
    except (ValueError, TypeError, KeyError) as exc:
        handler._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
    except FileNotFoundError:
        handler._send_json(HTTPStatus.NOT_FOUND, {"error": "The audio file is unavailable"})
    except OSError:
        handler._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                           {"error": "Local files could not be updated; check disk space and permissions"})
    except Exception:
        logger.exception("Response request failed")
        handler._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Studio hit an unexpected error; see its console"})
    return True
