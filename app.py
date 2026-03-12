"""
=============================================================================
Decision Support System (DSS) — Flask REST API
=============================================================================
Author      : AI Healthcare DSS
Version     : 1.0.0
Description : Flask API layer for the Exercise Recommendation Engine.
              Exposes a POST /recommend endpoint that accepts patient health
              data and returns personalised safe exercise recommendations.

Usage
-----
    pip install flask flask-cors
    python app.py

Endpoints
---------
    GET  /           — Health check / welcome message
    POST /recommend  — Exercise recommendations
=============================================================================
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import logging
import traceback
from datetime import datetime

# ---------------------------------------------------------------------------
# Import the recommendation engine
# Assumes recommendation_engine.py is in the same directory as this file.
# ---------------------------------------------------------------------------
from recommendation_engine import get_recommendations_from_request


# ---------------------------------------------------------------------------
# App factory — keeps config, CORS, and logging in one clean place
# ---------------------------------------------------------------------------

def create_app() -> Flask:
    """
    Application factory. Creates and configures the Flask app instance.

    Using a factory function (rather than a bare module-level app) makes
    the app easier to test and to configure for different environments
    (development, staging, production) without code changes.

    Returns
    -------
    Flask — Fully configured Flask application.
    """
    app = Flask(__name__)

    # ------------------------------------------------------------------
    # CORS — allow all origins so any frontend (React, Vue, mobile, etc.)
    # can call the API. In production, replace "*" with your actual domain:
    #   CORS(app, resources={r"/*": {"origins": "https://yourdomain.com"}})
    # ------------------------------------------------------------------
    CORS(app, resources={r"/*": {"origins": "*"}})

    # ------------------------------------------------------------------
    # Logging — write timestamped INFO-level logs to the console.
    # Swap StreamHandler for a FileHandler to persist logs on disk.
    # ------------------------------------------------------------------
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  [%(levelname)s]  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    app.logger.setLevel(logging.INFO)

    # ------------------------------------------------------------------
    # Register all route blueprints / handlers
    # ------------------------------------------------------------------
    _register_routes(app)
    _register_error_handlers(app)

    return app


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def _register_routes(app: Flask) -> None:
    """Attach all URL rules to the Flask app."""

    # ------------------------------------------------------------------
    # GET /  — Welcome / health-check endpoint
    # ------------------------------------------------------------------
    @app.route("/", methods=["GET"])
    def index():
        """
        Health-check endpoint.
        Returns a welcome message and basic API metadata so clients can
        confirm the service is running before making recommendation calls.
        """
        return jsonify({
            "status":  "ok",
            "message": "Welcome to the DSS Exercise Recommendation API",
            "version": "1.0.0",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "endpoints": {
                "GET  /":          "This welcome message",
                "POST /recommend": "Get personalised exercise recommendations",
            },
            "supported_diseases": [
                "Hypertension",
                "Type 2 Diabetes",
                "Osteoarthritis",
                "Osteoporosis",
                "Parkinson's Disease",
            ],
        }), 200

    # ------------------------------------------------------------------
    # POST /recommend  — Main recommendation endpoint
    # ------------------------------------------------------------------
    @app.route("/recommend", methods=["POST"])
    def recommend():
        """
        Accept patient health data and return safe exercise recommendations.

        Request body (JSON)
        -------------------
        {
            "age":        70,           // integer, required
            "disease":    "Osteoarthritis",  // string, required
            "mobility":   "low",        // "low" | "medium" | "high", required
            "pain_level": "medium"      // "low" | "medium" | "high", required
        }

        Responses
        ---------
        200 OK       — Recommendations returned successfully.
        400 Bad Request  — Missing fields or invalid values.
        415 Unsupported Media Type — Request body is not JSON.
        500 Internal Server Error — Unexpected engine failure.
        """

        # --- 1. Enforce JSON content type ---
        if not request.is_json:
            app.logger.warning("Non-JSON request received on /recommend")
            return _error_response(
                "Request Content-Type must be application/json.",
                status=415,
            )

        body = request.get_json(silent=True)

        # --- 2. Guard against completely empty / unparseable body ---
        if not body:
            return _error_response(
                "Request body is empty or could not be parsed as JSON.",
                status=400,
            )

        # --- 3. Validate required fields are present ---
        required = ["age", "disease", "mobility", "pain_level"]
        missing = [field for field in required if field not in body]
        if missing:
            return _error_response(
                f"Missing required field(s): {', '.join(missing)}",
                status=400,
                details={"required_fields": required},
            )

        # --- 4. Log the incoming request (no PHI beyond what's needed) ---
        app.logger.info(
            "Recommendation request — disease: %s | age: %s | "
            "mobility: %s | pain: %s",
            body.get("disease"), body.get("age"),
            body.get("mobility"), body.get("pain_level"),
        )

        # --- 5. Delegate to the recommendation engine ---
        result = get_recommendations_from_request(body)

        # --- 6. Surface engine-level validation errors as 400 responses ---
        if "error" in result:
            app.logger.warning("Engine validation error: %s", result["error"])
            return _error_response(result["error"], status=400)

        # --- 7. Return successful recommendations ---
        app.logger.info(
            "Recommendations returned: %s", result.get("recommended_exercises")
        )
        return jsonify({
            "status": "success",
            "data":   result,
        }), 200


# ---------------------------------------------------------------------------
# Error handlers — catch-all for unhandled exceptions and 404 / 405
# ---------------------------------------------------------------------------

def _register_error_handlers(app: Flask) -> None:
    """Register global HTTP error handlers."""

    @app.errorhandler(404)
    def not_found(err):
        return _error_response(
            f"Endpoint not found: {request.method} {request.path}",
            status=404,
        )

    @app.errorhandler(405)
    def method_not_allowed(err):
        return _error_response(
            f"Method '{request.method}' is not allowed on {request.path}.",
            status=405,
        )

    @app.errorhandler(Exception)
    def unhandled_exception(err):
        """
        Catch-all for any unexpected error. Logs the full traceback server-
        side but returns a safe, generic message to the client so internal
        implementation details are never exposed.
        """
        app.logger.error(
            "Unhandled exception on %s %s:\n%s",
            request.method, request.path, traceback.format_exc(),
        )
        return _error_response(
            "An unexpected server error occurred. Please try again later.",
            status=500,
        )


# ---------------------------------------------------------------------------
# Helper — build a consistent error response envelope
# ---------------------------------------------------------------------------

def _error_response(message: str, status: int, details: dict = None) -> tuple:
    """
    Build a standardised JSON error response.

    Parameters
    ----------
    message : str   — Human-readable error description.
    status  : int   — HTTP status code.
    details : dict  — Optional extra context (e.g. required fields list).

    Returns
    -------
    tuple — (flask.Response, int) ready to be returned from a route.
    """
    body = {
        "status":  "error",
        "code":    status,
        "message": message,
    }
    if details:
        body["details"] = details

    return jsonify(body), status


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Development server entry point.

    For production, replace this with a WSGI server:
        gunicorn -w 4 -b 0.0.0.0:5000 "app:create_app()"
    """
    dss_app = create_app()

    dss_app.logger.info("Starting DSS Exercise Recommendation API on http://localhost:5000")

    dss_app.run(
        host="0.0.0.0",   # Accessible from any network interface
        port=5000,
        debug=True,       # Set to False in production
    )
