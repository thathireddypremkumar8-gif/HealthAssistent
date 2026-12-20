"""
chatbot package - Core AI logic for Health Assistant - CovidCare.
"""

from chatbot.groq_client import ChatbotError, GroqChatbotClient
from chatbot.memory import ConversationMemoryManager
from chatbot.prompts import (
    USER_MODES,
    build_system_prompt,
    get_all_modes_public,
    get_user_mode_info,
    is_valid_user_type,
    normalize_user_type,
)
from chatbot.safety import (
    EMERGENCY_NUMBER_INDIA,
    MEDICAL_DISCLAIMER,
    SAFETY_SYSTEM_INSTRUCTIONS,
    MedicalSafetyGuard,
    SafetyCheckResult,
)

__all__ = [
    "ChatbotError",
    "GroqChatbotClient",
    "ConversationMemoryManager",
    "USER_MODES",
    "build_system_prompt",
    "get_all_modes_public",
    "get_user_mode_info",
    "is_valid_user_type",
    "normalize_user_type",
    "EMERGENCY_NUMBER_INDIA",
    "MEDICAL_DISCLAIMER",
    "SAFETY_SYSTEM_INSTRUCTIONS",
    "MedicalSafetyGuard",
    "SafetyCheckResult",
]
