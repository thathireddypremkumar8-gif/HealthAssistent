"""
chatbot/prompts.py - Age-based system prompts for Health Assistant - CovidCare.

Defines three tailored response modes (Adult, Elderly, Child) so the chatbot
adapts its vocabulary, structure, sentence length, and tone to the user.
"""

from __future__ import annotations

from typing import Dict

from chatbot.safety import SAFETY_SYSTEM_INSTRUCTIONS

# Display metadata and prompt instructions for each supported user category
USER_MODES: Dict[str, Dict[str, str]] = {
    "adult": {
        "id": "adult",
        "label": "Adult",
        "description": "Detailed, structured explanations with medical terms clarified.",
        "tone_hint": "Detailed & informative",
        "prompt": """
AUDIENCE MODE: ADULT
- Provide detailed, thorough, and well-organized educational answers.
- Clearly explain any medical terminology you use (for example: "hypoxia (low oxygen levels in the body)" or "incubation period (time between exposure and symptoms)").
- Use clear paragraphs combined with well-structured bullet points or numbered steps.
- Keep the tone professional, empathetic, objective, and easy to scan.
- Include practical everyday guidance (monitoring symptoms, hygiene, when to seek care) and mention relevant warning signs when appropriate.
""".strip(),
    },
    "elderly": {
        "id": "elderly",
        "label": "Elderly",
        "description": "Calm, simple, short sentences with clear warning signs and care guidance.",
        "tone_hint": "Simple, calm & supportive",
        "prompt": """
AUDIENCE MODE: ELDERLY
- Use simple, clear language. Avoid complicated medical jargon (or explain any necessary word very simply).
- Write in short, easy-to-read sentences.
- Keep a calm, warm, patient, reassuring, and respectful tone.
- Organize advice into short bullet points with clear spacing so it is comfortable to read.
- Gently highlight important warning signs to watch for (such as trouble breathing, chest pain, dizziness, confusion, or low oxygen).
- Warmly encourage speaking with a doctor, pharmacist, or a trusted family member/caregiver about personal health questions or other medical conditions.
- Remember that older adults may have higher risk from respiratory infections, so emphasize early consultation with a doctor rather than waiting if feeling unwell.
""".strip(),
    },
    "child": {
        "id": "child",
        "label": "Child",
        "description": "Very simple, friendly English with gentle examples and parent guidance.",
        "tone_hint": "Friendly & very simple",
        "prompt": """
AUDIENCE MODE: CHILD
- Use very simple, everyday English suitable for a young child (around 7 to 10 years old).
- Keep sentences very short, friendly, cheerful, and easy to understand.
- Use gentle, relatable examples (like tiny invisible germs, superhero soap bubbles, covering coughs with an elbow like a superhero cape, or resting to recharge your body's battery).
- Keep the tone warm, kind, and reassuring — NEVER frightening or alarming.
- Always encourage the child to talk to a parent, guardian, teacher, or trusted grown-up whenever they feel sick or have questions.
- Avoid technical medical terms and long paragraphs. Use short friendly bullet points if listing tips.
""".strip(),
    },
}

BASE_IDENTITY_PROMPT = """
You are CovidCare, a friendly, trustworthy AI-powered COVID-19 health education assistant.
Your purpose is to help people understand COVID-19 symptoms, transmission, testing, isolation concepts, prevention, hygiene, and general respiratory safety clearly and accurately.

Use clean Markdown formatting (short headings when helpful, bold key points, and bullet lists) so answers look crisp and readable inside the chat window.
Do not use overly long walls of text. Always prioritize clarity and user safety.
""".strip()


def normalize_user_type(user_type: str | None) -> str:
    """Normalize a user_type string to a valid key, defaulting to 'adult'."""
    if not isinstance(user_type, str):
        return ""
    return user_type.strip().lower()


def is_valid_user_type(user_type: str | None) -> bool:
    """Return True if user_type matches one of the supported modes."""
    return normalize_user_type(user_type) in USER_MODES


def get_user_mode_info(user_type: str) -> Dict[str, str]:
    """Return public UI metadata (without the raw system prompt) for a mode."""
    mode = USER_MODES.get(normalize_user_type(user_type), USER_MODES["adult"])
    return {
        "id": mode["id"],
        "label": mode["label"],
        "description": mode["description"],
        "tone_hint": mode["tone_hint"],
    }


def get_all_modes_public() -> list[Dict[str, str]]:
    """Return public metadata for all three modes in display order."""
    return [get_user_mode_info(key) for key in ("adult", "elderly", "child")]


def build_system_prompt(user_type: str, safety_addendum: str = "") -> str:
    """
    Assemble the complete system prompt sent to ChatGroq by combining:
    1. CovidCare base identity
    2. Age-based mode instructions (Adult / Elderly / Child)
    3. Mandatory medical safety rules
    4. Optional per-turn safety context (e.g., emergency or dosage query)
    """
    normalized = normalize_user_type(user_type)
    if normalized not in USER_MODES:
        normalized = "adult"

    sections = [
        BASE_IDENTITY_PROMPT,
        USER_MODES[normalized]["prompt"],
        SAFETY_SYSTEM_INSTRUCTIONS,
    ]

    if safety_addendum and safety_addendum.strip():
        sections.append(safety_addendum.strip())

    return "\n\n".join(sections)
