"""
config.py - Centralized configuration for Health Assistant - CovidCare.

Loads environment variables from the local .env file using python-dotenv
and exposes application constants and validation helpers.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

# Base directory of the CovidCare project
BASE_DIR = Path(__file__).resolve().parent

# Load variables from .env in the project root (if it exists)
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

# Placeholder values used in .env.example so we can detect unconfigured keys
_API_KEY_PLACEHOLDERS = {
    "",
    "your_groq_api_key",
    "your_groq_api_key_here",
    "gsk_your_api_key",
    "replace_me",
}

_MODEL_PLACEHOLDERS = {
    "",
    "your_supported_groq_model",
    "replace_me",
}

_SECRET_PLACEHOLDERS = {
    "",
    "change_this_secret_key",
    "your_secret_key",
    "replace_me",
}


class Config:
    """Application configuration loaded from environment variables."""

    # Project metadata
    APP_NAME = "Health Assistant - CovidCare"
    APP_SHORT_NAME = "CovidCare"
    APP_VERSION = "1.0.0"
    APP_DESCRIPTION = (
        "An AI-powered educational COVID-19 health information assistant "
        "built with Python, Flask, LangChain, and Groq."
    )

    # Required medical disclaimer (displayed in UI and returned by /api/info)
    MEDICAL_DISCLAIMER = (
        "CovidCare is an AI-powered educational health information assistant. "
        "It does not provide medical diagnosis, prescriptions, or professional "
        "medical advice."
    )

    EMERGENCY_NUMBER_INDIA = "112"

    # Flask secret key for signing session cookies
    _raw_secret = os.getenv("SECRET_KEY", "").strip()
    SECRET_KEY = (
        secrets.token_hex(32)
        if _raw_secret.lower() in _SECRET_PLACEHOLDERS
        else _raw_secret
    )
    SECRET_KEY_IS_EPHEMERAL = _raw_secret.lower() in _SECRET_PLACEHOLDERS

    # Flask cookie security settings
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"
    SESSION_COOKIE_NAME = "covidcare_session"

    # Groq API settings
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
    _raw_model = os.getenv("GROQ_MODEL", "").strip()
    GROQ_MODEL = (
        DEFAULT_GROQ_MODEL
        if _raw_model.lower() in _MODEL_PLACEHOLDERS
        else _raw_model
    )

    # Model generation parameters
    GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.35"))
    GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "1024"))
    REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "45"))

    # Validation and memory limits
    SUPPORTED_USER_TYPES = ("adult", "elderly", "child")
    DEFAULT_USER_TYPE = "adult"
    MAX_MESSAGE_LENGTH = 2000
    MAX_MEMORY_MESSAGES = 20  # Maximum past messages (10 user + 10 assistant turns)
    MAX_SESSIONS_PER_USER = 50

    # Suggested starter questions shown on the dashboard
    SUGGESTED_QUESTIONS = [
        "What are the common symptoms of COVID-19?",
        "How does COVID-19 spread?",
        "How can I prevent COVID-19?",
        "When should I get tested?",
        "What should I do if I have a fever?",
    ]

    # Server configuration
    HOST = os.getenv("FLASK_HOST", "127.0.0.1")
    PORT = int(os.getenv("FLASK_PORT", "5000"))
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    @classmethod
    def is_api_key_configured(cls) -> bool:
        """Return True if a non-placeholder GROQ_API_KEY is present."""
        return cls.GROQ_API_KEY.lower() not in _API_KEY_PLACEHOLDERS

    @classmethod
    def get_public_info(cls) -> dict:
        """Return non-sensitive project information safe for the frontend."""
        return {
            "name": cls.APP_NAME,
            "short_name": cls.APP_SHORT_NAME,
            "version": cls.APP_VERSION,
            "description": cls.APP_DESCRIPTION,
            "model": cls.GROQ_MODEL,
            "api_configured": cls.is_api_key_configured(),
            "disclaimer": cls.MEDICAL_DISCLAIMER,
            "emergency_number": cls.EMERGENCY_NUMBER_INDIA,
            "supported_user_types": list(cls.SUPPORTED_USER_TYPES),
            "suggested_questions": list(cls.SUGGESTED_QUESTIONS),
            "max_message_length": cls.MAX_MESSAGE_LENGTH,
            "tech_stack": [
                "Python",
                "Flask",
                "LangChain",
                "Groq API (ChatGroq)",
                "Server-Sent Events (SSE)",
                "HTML5 / CSS3 / JavaScript",
            ],
        }
