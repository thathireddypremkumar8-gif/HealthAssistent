"""
app.py - Main Flask server for Health Assistant - CovidCare.

Serves both the frontend single-page application and the backend REST / SSE APIs:
- GET  /                          -> Frontend web application
- GET  /api/health                -> Backend status & Groq readiness check
- GET  /api/info                  -> Project metadata, modes, disclaimer
- GET  /api/sessions              -> Current user's saved conversation list
- GET  /api/sessions/<session_id> -> Messages inside one owned conversation
- POST /api/new-chat              -> Create a new isolated conversation session
- POST /api/clear-memory          -> Clear (or delete) a session's history
- POST /api/chat                  -> Non-streaming AI chat response
- POST /api/chat/stream           -> Streaming AI chat response (SSE)
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    session,
    stream_with_context,
)
from flask_cors import CORS

from chatbot import (
    ChatbotError,
    ConversationMemoryManager,
    GroqChatbotClient,
    MedicalSafetyGuard,
    build_system_prompt,
    get_all_modes_public,
    is_valid_user_type,
    normalize_user_type,
)
from config import Config

# Configure clean console logging for easy debugging in VS Code
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("covidcare.app")


def create_app() -> Flask:
    """Application factory creating and configuring the Flask app."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(Config)

    # Allow credentialed CORS requests for local development tools
    CORS(
        app,
        supports_credentials=True,
        resources={r"/api/*": {"origins": "*"}},
    )

    # Core services initialized once per Flask app instance
    groq_client = GroqChatbotClient(Config)
    memory_manager = ConversationMemoryManager(
        max_context_messages=Config.MAX_MEMORY_MESSAGES,
        max_sessions_per_owner=Config.MAX_SESSIONS_PER_USER,
    )
    safety_guard = MedicalSafetyGuard()

    # Attach services to app so tests/extensions can inspect them if needed
    app.extensions["groq_client"] = groq_client
    app.extensions["memory_manager"] = memory_manager
    app.extensions["safety_guard"] = safety_guard

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------

    def get_or_create_owner_id() -> str:
        """
        Return the unique owner ID stored in this browser's signed HTTP-only cookie.
        Used to strictly isolate one user's conversations from another user.
        """
        owner_id = session.get("owner_id")
        if not owner_id or not isinstance(owner_id, str):
            owner_id = str(uuid.uuid4())
            session["owner_id"] = owner_id
            session.permanent = True
        return owner_id

    def parse_json_body() -> Tuple[Dict[str, Any] | None, Tuple[Response, int] | None]:
        """Safely parse a JSON request body and return friendly errors on failure."""
        if not request.is_json:
            return None, (
                jsonify({"error": "Request body must be valid JSON.", "code": "invalid_content_type"}),
                400,
            )
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return None, (
                jsonify({"error": "Malformed JSON payload.", "code": "invalid_json"}),
                400,
            )
        return data, None

    def validate_chat_payload(
        data: Dict[str, Any],
        owner_id: str,
    ) -> Tuple[Dict[str, Any] | None, Tuple[Response, int] | None]:
        """Validate incoming fields for /api/chat and /api/chat/stream."""
        raw_message = data.get("message")
        if not isinstance(raw_message, str) or not raw_message.strip():
            return None, (
                jsonify({"error": "Please enter a question before sending.", "code": "empty_message"}),
                400,
            )

        message = raw_message.strip()
        if len(message) > Config.MAX_MESSAGE_LENGTH:
            return None, (
                jsonify(
                    {
                        "error": (
                            f"Your message is too long ({len(message)} characters). "
                            f"Please keep it under {Config.MAX_MESSAGE_LENGTH} characters."
                        ),
                        "code": "message_too_long",
                    }
                ),
                400,
            )

        # Validate user category (adult / elderly / child)
        raw_user_type = data.get("user_type", Config.DEFAULT_USER_TYPE)
        if not is_valid_user_type(raw_user_type):
            return None, (
                jsonify(
                    {
                        "error": (
                            "Invalid user category. Please choose one of: "
                            + ", ".join(Config.SUPPORTED_USER_TYPES)
                            + "."
                        ),
                        "code": "invalid_user_type",
                    }
                ),
                400,
            )
        user_type = normalize_user_type(raw_user_type)

        # Parse memory toggle strictly as boolean
        raw_memory = data.get("memory_enabled", True)
        if isinstance(raw_memory, bool):
            memory_enabled = raw_memory
        elif isinstance(raw_memory, str) and raw_memory.lower() in {"true", "false"}:
            memory_enabled = raw_memory.lower() == "true"
        else:
            return None, (
                jsonify(
                    {
                        "error": "memory_enabled must be true or false.",
                        "code": "invalid_memory_flag",
                    }
                ),
                400,
            )

        # Validate session_id and block cross-user access
        raw_session_id = data.get("session_id")
        if raw_session_id is not None and not isinstance(raw_session_id, str):
            return None, (
                jsonify({"error": "session_id must be a string.", "code": "invalid_session"}),
                400,
            )
        session_id = (raw_session_id or "").strip() or None
        if session_id and len(session_id) > 100:
            return None, (
                jsonify({"error": "Invalid session identifier.", "code": "invalid_session"}),
                400,
            )
        if session_id and memory_manager.session_belongs_to_other_owner(owner_id, session_id):
            return None, (
                jsonify(
                    {
                        "error": "You do not have permission to access this conversation session.",
                        "code": "session_forbidden",
                    }
                ),
                403,
            )

        return {
            "message": message,
            "user_type": user_type,
            "memory_enabled": memory_enabled,
            "session_id": session_id,
        }, None

    def format_sse_event(event_name: str, payload: Dict[str, Any]) -> str:
        """Format a dictionary as a valid Server-Sent Events (SSE) message."""
        return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    # ------------------------------------------------------------------
    # Global security headers
    # ------------------------------------------------------------------

    @app.after_request
    def add_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    # ------------------------------------------------------------------
    # Frontend route
    # ------------------------------------------------------------------

    @app.route("/", methods=["GET"])
    def index():
        """Serve the single-page CovidCare web application."""
        get_or_create_owner_id()
        return render_template(
            "index.html",
            app_name=Config.APP_NAME,
            disclaimer=Config.MEDICAL_DISCLAIMER,
            emergency_number=Config.EMERGENCY_NUMBER_INDIA,
            suggested_questions=Config.SUGGESTED_QUESTIONS,
            modes=get_all_modes_public(),
            api_configured=groq_client.is_configured(),
            model_name=Config.GROQ_MODEL,
        )

    # ------------------------------------------------------------------
    # Health & Info APIs
    # ------------------------------------------------------------------

    @app.route("/api/health", methods=["GET"])
    def health():
        """Return backend health status and Groq readiness."""
        groq_status = groq_client.get_status()
        return jsonify(
            {
                "status": "ok",
                "app": Config.APP_NAME,
                "version": Config.APP_VERSION,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "groq": groq_status,
            }
        )

    @app.route("/api/info", methods=["GET"])
    def info():
        """Return public project details, modes, and medical disclaimer."""
        payload = Config.get_public_info()
        payload["modes"] = get_all_modes_public()
        return jsonify(payload)

    # ------------------------------------------------------------------
    # Session / Conversation History APIs
    # ------------------------------------------------------------------

    @app.route("/api/sessions", methods=["GET"])
    def list_sessions():
        """List all saved conversations belonging strictly to the current user."""
        owner_id = get_or_create_owner_id()
        sessions = memory_manager.list_sessions(owner_id)
        return jsonify({"sessions": sessions})

    @app.route("/api/sessions/<session_id>", methods=["GET"])
    def get_session(session_id: str):
        """Fetch full message history for one conversation owned by the current user."""
        owner_id = get_or_create_owner_id()
        if memory_manager.session_belongs_to_other_owner(owner_id, session_id):
            return (
                jsonify(
                    {
                        "error": "You do not have permission to view this conversation.",
                        "code": "session_forbidden",
                    }
                ),
                403,
            )

        record = memory_manager.get_session_messages(owner_id, session_id)
        if record is None:
            return (
                jsonify({"error": "Conversation not found.", "code": "session_not_found"}),
                404,
            )
        return jsonify(record)

    @app.route("/api/new-chat", methods=["POST"])
    def new_chat():
        """Create a brand-new conversation session for the current user."""
        owner_id = get_or_create_owner_id()
        data = request.get_json(silent=True) or {}
        raw_user_type = data.get("user_type", Config.DEFAULT_USER_TYPE)
        user_type = (
            normalize_user_type(raw_user_type)
            if is_valid_user_type(raw_user_type)
            else Config.DEFAULT_USER_TYPE
        )

        summary = memory_manager.create_session(owner_id, user_type=user_type)
        return jsonify(
            {
                "status": "ok",
                "message": "Started a new conversation.",
                **summary,
            }
        )

    @app.route("/api/clear-memory", methods=["POST"])
    def clear_memory():
        """Clear stored conversation history for the given session owned by this user."""
        owner_id = get_or_create_owner_id()
        data, err = parse_json_body()
        if err:
            return err

        session_id = str(data.get("session_id") or "").strip()
        delete_session = bool(data.get("delete_session", False))

        if not session_id:
            return (
                jsonify({"error": "session_id is required to clear chat memory.", "code": "missing_session_id"}),
                400,
            )

        if memory_manager.session_belongs_to_other_owner(owner_id, session_id):
            return (
                jsonify(
                    {
                        "error": "You do not have permission to clear this conversation.",
                        "code": "session_forbidden",
                    }
                ),
                403,
            )

        cleared = memory_manager.clear_session(
            owner_id,
            session_id,
            delete_record=delete_session,
        )
        return jsonify(
            {
                "status": "ok",
                "cleared": cleared,
                "deleted": delete_session and cleared,
                "session_id": session_id,
                "message": (
                    "Conversation memory has been cleared."
                    if cleared
                    else "No saved history existed for this conversation."
                ),
            }
        )

    # ------------------------------------------------------------------
    # Standard (non-streaming) Chat API
    # ------------------------------------------------------------------

    @app.route("/api/chat", methods=["POST"])
    def chat():
        """Process a user question and return a full AI response as JSON."""
        owner_id = get_or_create_owner_id()
        data, err = parse_json_body()
        if err:
            return err

        validated, val_err = validate_chat_payload(data, owner_id)
        if val_err:
            return val_err

        message = validated["message"]
        user_type = validated["user_type"]
        memory_enabled = validated["memory_enabled"]

        # Ensure session exists under this user's private namespace
        session_record = memory_manager.ensure_session(
            owner_id,
            validated["session_id"],
            user_type=user_type,
        )
        session_id = session_record["session_id"]

        # Safety check on user input before calling the LLM
        safety_check = safety_guard.check_user_input(message, user_type=user_type)
        safety_alert = safety_check.to_alert_dict()

        # Build age-tailored + safety-enforced system prompt
        system_prompt = build_system_prompt(
            user_type=user_type,
            safety_addendum=safety_check.prompt_addendum,
        )

        # Memory ON -> pass prior LangChain messages; Memory OFF -> send empty list
        history = (
            memory_manager.get_langchain_history(owner_id, session_id)
            if memory_enabled
            else []
        )

        try:
            response_text = groq_client.generate_response(
                system_prompt=system_prompt,
                user_message=message,
                history=history,
            )
        except ChatbotError as exc:
            return jsonify({"error": exc.user_message, "code": exc.code}), exc.status_code
        except Exception as exc:
            logger.exception("Unexpected error in /api/chat: %s", exc)
            return (
                jsonify(
                    {
                        "error": "Something went wrong while generating a reply. Please try again.",
                        "code": "unexpected_error",
                    }
                ),
                500,
            )

        # Post-check assistant response for safety compliance
        safety_note = safety_guard.review_assistant_response(
            response_text,
            input_check=safety_check,
            user_type=user_type,
        )

        # Store exchange (marking whether it participates in future LLM memory)
        summary = memory_manager.add_exchange(
            owner_id=owner_id,
            session_id=session_id,
            user_message=message,
            assistant_message=response_text,
            user_type=user_type,
            include_in_memory=memory_enabled,
            safety_alert=safety_alert,
            safety_note=safety_note,
        )

        return jsonify(
            {
                "response": response_text,
                "session_id": session_id,
                "user_type": user_type,
                "memory_enabled": memory_enabled,
                "safety_alert": safety_alert,
                "safety_note": safety_note,
                "disclaimer": Config.MEDICAL_DISCLAIMER,
                "title": summary["title"],
                "message_count": summary["message_count"],
                "memory_message_count": summary["memory_message_count"],
                "timestamp": summary["updated_at"],
            }
        )

    # ------------------------------------------------------------------
    # Streaming Chat API (Server-Sent Events)
    # ------------------------------------------------------------------

    @app.route("/api/chat/stream", methods=["POST"])
    def chat_stream():
        """Stream an AI response token-by-token using Server-Sent Events (SSE)."""
        owner_id = get_or_create_owner_id()
        data, err = parse_json_body()
        if err:
            return err

        validated, val_err = validate_chat_payload(data, owner_id)
        if val_err:
            return val_err

        # Fail fast before opening an SSE stream if API key is missing
        if not groq_client.is_configured():
            return (
                jsonify(
                    {
                        "error": (
                            "Groq API key is not configured yet. Please open your .env file, "
                            "set GROQ_API_KEY to your real key from console.groq.com, and restart CovidCare."
                        ),
                        "code": "missing_api_key",
                    }
                ),
                503,
            )

        message = validated["message"]
        user_type = validated["user_type"]
        memory_enabled = validated["memory_enabled"]

        session_record = memory_manager.ensure_session(
            owner_id,
            validated["session_id"],
            user_type=user_type,
        )
        session_id = session_record["session_id"]

        safety_check = safety_guard.check_user_input(message, user_type=user_type)
        safety_alert = safety_check.to_alert_dict()

        system_prompt = build_system_prompt(
            user_type=user_type,
            safety_addendum=safety_check.prompt_addendum,
        )

        # Memory ON -> include prior messages; Memory OFF -> current turn only
        history = (
            memory_manager.get_langchain_history(owner_id, session_id)
            if memory_enabled
            else []
        )

        def generate_sse():
            chunks = []
            # Send initial metadata event so the UI can show safety alerts immediately
            yield format_sse_event(
                "meta",
                {
                    "session_id": session_id,
                    "user_type": user_type,
                    "memory_enabled": memory_enabled,
                    "safety_alert": safety_alert,
                    "context_messages_used": len(history),
                },
            )

            try:
                for token in groq_client.stream_response(
                    system_prompt=system_prompt,
                    user_message=message,
                    history=history,
                ):
                    chunks.append(token)
                    yield format_sse_event("token", {"text": token})

                full_response = "".join(chunks).strip()
                safety_note = safety_guard.review_assistant_response(
                    full_response,
                    input_check=safety_check,
                    user_type=user_type,
                )

                summary = memory_manager.add_exchange(
                    owner_id=owner_id,
                    session_id=session_id,
                    user_message=message,
                    assistant_message=full_response,
                    user_type=user_type,
                    include_in_memory=memory_enabled,
                    safety_alert=safety_alert,
                    safety_note=safety_note,
                )

                yield format_sse_event(
                    "done",
                    {
                        "session_id": session_id,
                        "full_response": full_response,
                        "safety_note": safety_note,
                        "title": summary["title"],
                        "message_count": summary["message_count"],
                        "memory_message_count": summary["memory_message_count"],
                        "timestamp": summary["updated_at"],
                    },
                )
            except GeneratorExit:
                logger.info("Client cancelled SSE stream for session=%s", session_id)
                return
            except ChatbotError as exc:
                yield format_sse_event(
                    "error",
                    {"error": exc.user_message, "code": exc.code},
                )
            except Exception as exc:
                logger.exception("Unexpected error during streaming: %s", exc)
                yield format_sse_event(
                    "error",
                    {
                        "error": "The response stream was interrupted unexpectedly. Please try again.",
                        "code": "stream_interrupted",
                    },
                )

        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
        return Response(
            stream_with_context(generate_sse()),
            mimetype="text/event-stream",
            headers=headers,
        )

    # ------------------------------------------------------------------
    # Clean JSON Error Handlers (never leak Python tracebacks)
    # ------------------------------------------------------------------

    @app.errorhandler(404)
    def handle_404(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "API endpoint not found.", "code": "not_found"}), 404
        return jsonify({"error": "Page not found."}), 404

    @app.errorhandler(405)
    def handle_405(_error):
        return jsonify({"error": "HTTP method not allowed for this endpoint.", "code": "method_not_allowed"}), 405

    @app.errorhandler(500)
    def handle_500(error):
        logger.exception("Unhandled server error: %s", error)
        if request.path.startswith("/api/"):
            return jsonify({"error": "An internal server error occurred. Please try again.", "code": "server_error"}), 500
        return jsonify({"error": "An internal server error occurred."}), 500

    return app


# Create the WSGI application object for `python app.py` or production servers
app = create_app()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print(f"  {Config.APP_NAME} v{Config.APP_VERSION}")
    print(f"  Running at : http://{Config.HOST}:{Config.PORT}")
    print(f"  Groq Model : {Config.GROQ_MODEL}")
    if Config.is_api_key_configured():
        print("  API Status : GROQ_API_KEY detected")
    else:
        print("  API Status : [!] GROQ_API_KEY not set in .env yet")
        print("               Edit CovidCare/.env and restart to enable AI replies.")
    if Config.SECRET_KEY_IS_EPHEMERAL:
        print("  Session Key: Generated temporary secret (set SECRET_KEY in .env for persistence)")
    print("=" * 60 + "\n")

    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
        threaded=True,
    )
