"""
chatbot/safety.py - Medical safety guardrails for Health Assistant - CovidCare.

Provides:
1. Mandatory safety instructions injected into every LLM system prompt.
2. Pre-generation input checks (urgent symptoms, prescription/dosage asks,
   diagnosis asks).
3. Post-generation safety checks to gently reinforce disclaimers or emergency
   guidance without breaking normal educational replies.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

MEDICAL_DISCLAIMER = (
    "CovidCare is an AI-powered educational health information assistant. "
    "It does not provide medical diagnosis, prescriptions, or professional "
    "medical advice."
)

EMERGENCY_NUMBER_INDIA = "112"

# Safety rules embedded inside every system prompt sent to ChatGroq
SAFETY_SYSTEM_INSTRUCTIONS = """
MANDATORY MEDICAL SAFETY RULES (ALWAYS FOLLOW):
1. You provide GENERAL EDUCATIONAL information about COVID-19 and respiratory health ONLY.
2. NEVER diagnose medical conditions. NEVER tell the user "you have COVID-19", "you probably have COVID-19", or confirm any illness.
3. NEVER prescribe medicines, recommend specific prescription drugs, or give medicine dosages (including milligram amounts, tablet counts, or dosing schedules).
4. NEVER suggest unproven or unverified cures as medical treatments.
5. ALWAYS encourage consulting a qualified healthcare professional (doctor, pediatrician, pharmacist, or local clinic) for personal medical decisions, testing advice, or treatment.
6. CLEARLY highlight urgent warning signs when relevant, such as:
   - Trouble breathing or severe shortness of breath
   - Persistent pain or pressure in the chest
   - New confusion or difficulty staying awake
   - Pale, gray, or blue-colored skin, lips, or nail beds
   - Dangerously low oxygen saturation (SpO2) or inability to keep fluids down
7. For medical emergencies in India, ALWAYS recommend calling 112 immediately or going to the nearest emergency department.
8. Do NOT present outdated 2020-era COVID-19 rules (such as fixed universal quarantine lengths) as current official policy. Advise checking current guidance from WHO, India's Ministry of Health and Family Welfare (MoHFW), or local health authorities.
9. Stay respectful, supportive, accurate, and calm. Never cause unnecessary panic.
10. If a user asks about something unrelated to COVID-19 or general health education, politely explain that CovidCare specializes in COVID-19 health education and guide them back to relevant topics (or advise speaking to a qualified professional for other medical issues).
""".strip()


@dataclass
class SafetyCheckResult:
    """Structured result from inspecting a user message or model output."""

    is_emergency: bool = False
    is_medication_query: bool = False
    is_diagnosis_query: bool = False
    matched_triggers: List[str] = None
    banner_title: Optional[str] = None
    banner_message: Optional[str] = None
    prompt_addendum: str = ""

    def __post_init__(self) -> None:
        if self.matched_triggers is None:
            self.matched_triggers = []

    def to_alert_dict(self) -> Optional[Dict[str, object]]:
        """Return a JSON-serializable alert payload for the frontend, if needed."""
        if not (self.is_emergency or self.is_medication_query or self.is_diagnosis_query):
            return None
        return {
            "level": "emergency" if self.is_emergency else "info",
            "is_emergency": self.is_emergency,
            "is_medication_query": self.is_medication_query,
            "is_diagnosis_query": self.is_diagnosis_query,
            "title": self.banner_title,
            "message": self.banner_message,
            "emergency_number": EMERGENCY_NUMBER_INDIA if self.is_emergency else None,
            **({"triggers": self.matched_triggers} if self.matched_triggers else {}),
        }

    def to_dict(self) -> dict:
        return asdict(self)


class MedicalSafetyGuard:
    """Rule-based safety layer complementing the LLM's system prompt."""

    # Patterns indicating potentially urgent / emergency symptoms
    _EMERGENCY_PATTERNS = [
        (r"\b(can'?t|cannot|unable to|struggling to|hard to)\s+breathe\b", "difficulty breathing"),
        (r"\b(trouble|difficulty|severe shortness of)\s+breath(ing)?\b", "difficulty breathing"),
        (r"\b(chest pain|chest pressure|tightness in (my|the) chest|persistent pain in chest)\b", "chest pain or pressure"),
        (r"\b(blue|bluish|gray|grey|pale)\s+(lips|face|skin|nail\s*beds?)\b", "discolored lips or skin"),
        (r"\b(lips|face|skin|nail\s*beds?)\s+(are|is|look|looks|turned|turning)\s+(blue|bluish|gray|grey|pale)\b", "discolored lips or skin"),
        (r"\b(spo2|oxygen(\s+level|\s+saturation)?)\s*(is|of|dropped|below|<|under)?\s*(8\d|7\d|6\d|90|91|low)\b", "low oxygen level"),
        (r"\b(very low oxygen|oxygen dropping|gasping for air)\b", "low oxygen level"),
        (r"\b(unconscious|passed out|fainted|unresponsive|not waking up|unable to wake|won'?t wake up)\b", "unresponsiveness"),
        (r"\b(seizure|convulsion|slurred speech|stroke|heart attack)\b", "severe neurological or cardiac symptom"),
        (r"\b(new confusion|very confused|disoriented)\b", "confusion"),
        (r"\b(coughing up blood|severe dehydration)\b", "severe symptom"),
    ]

    # Patterns asking for prescriptions, specific drugs, or dosages
    _MEDICATION_PATTERNS = [
        r"\b(what|which)\s+(medicine|medication|drug|antibiotic|tablet|pill|syrup)\s+(should|can)\s+(i|we|my\s+\w+)\s+take\b",
        r"\b(prescribe|prescription|dosage|dose|how many mg|how many tablets|how many pills)\b",
        r"\b(mg\s+of|take\s+\d+\s*mg|paracetamol\s+dose|ibuprofen\s+dose|azithromycin|ivermectin|dexamethasone|remdesivir|hydroxychloroquine)\b",
    ]

    # Patterns asking the chatbot to diagnose the user
    _DIAGNOSIS_PATTERNS = [
        r"\bdo i have (covid|coronavirus|covid-?19|the virus)\b",
        r"\bam i (infected|covid positive|having covid)\b",
        r"\bdiagnose\s+(me|my|this)\b",
        r"\bcan you tell me if i have covid\b",
    ]

    # Post-generation check for accidental forbidden claims or dosages
    _UNSAFE_RESPONSE_PATTERNS = [
        r"\byou (definitely |clearly |likely )?have covid-?19\b",
        r"\bi diagnose you\b",
        r"\btake\s+\d+\s*(mg|ml|mcg|tablets?|pills?|capsules?)\b",
        r"\bi prescribe\b",
    ]

    def __init__(self) -> None:
        self._emergency_regex = [
            (re.compile(pattern, re.IGNORECASE), label)
            for pattern, label in self._EMERGENCY_PATTERNS
        ]
        self._medication_regex = [
            re.compile(pattern, re.IGNORECASE) for pattern in self._MEDICATION_PATTERNS
        ]
        self._diagnosis_regex = [
            re.compile(pattern, re.IGNORECASE) for pattern in self._DIAGNOSIS_PATTERNS
        ]
        self._unsafe_output_regex = [
            re.compile(pattern, re.IGNORECASE) for pattern in self._UNSAFE_RESPONSE_PATTERNS
        ]

    def check_user_input(self, message: str, user_type: str = "adult") -> SafetyCheckResult:
        """
        Inspect a user's message for urgent symptoms, medication requests,
        or diagnosis requests and build helpful safety context.
        """
        text = (message or "").strip()
        triggers: List[str] = []

        for regex, label in self._emergency_regex:
            if regex.search(text) and label not in triggers:
                triggers.append(label)

        is_emergency = len(triggers) > 0
        is_medication_query = any(r.search(text) for r in self._medication_regex)
        is_diagnosis_query = any(r.search(text) for r in self._diagnosis_regex)

        banner_title: Optional[str] = None
        banner_message: Optional[str] = None
        addenda: List[str] = []

        if is_emergency:
            banner_title, banner_message = self._build_emergency_banner(user_type)
            addenda.append(
                "URGENT SAFETY CONTEXT: The user mentioned potentially serious warning signs "
                f"({', '.join(triggers)}). Start your answer calmly and prominently by advising "
                "immediate emergency medical care — in India, call 112 right away (or tell a "
                "trusted adult immediately if in Child mode). Do not attempt to diagnose."
            )

        if is_medication_query:
            addenda.append(
                "SAFETY CONTEXT: The user is asking about medicines or dosages. "
                "Politely decline to prescribe medicines or suggest specific dosages. "
                "Share only general educational information and advise speaking with a doctor "
                "or pharmacist."
            )
            if not is_emergency:
                banner_title = "Educational Info Only"
                banner_message = (
                    "CovidCare cannot prescribe medicines or suggest dosages. "
                    "Please consult a doctor or pharmacist before taking any medication."
                )

        if is_diagnosis_query:
            addenda.append(
                "SAFETY CONTEXT: The user is asking if they have COVID-19. "
                "Clearly state that you cannot diagnose whether they have COVID-19, "
                "and explain how testing and speaking with a healthcare professional help."
            )
            if not is_emergency and not is_medication_query:
                banner_title = "No Diagnosis Provided"
                banner_message = (
                    "CovidCare cannot diagnose COVID-19. Consider taking an approved test "
                    "and consulting a healthcare professional for personal evaluation."
                )

        return SafetyCheckResult(
            is_emergency=is_emergency,
            is_medication_query=is_medication_query,
            is_diagnosis_query=is_diagnosis_query,
            matched_triggers=triggers,
            banner_title=banner_title,
            banner_message=banner_message,
            prompt_addendum="\n\n".join(addenda),
        )

    def _build_emergency_banner(self, user_type: str) -> tuple[str, str]:
        """Tailor urgent emergency guidance tone to the selected age category."""
        mode = (user_type or "adult").lower()
        if mode == "child":
            return (
                "Tell a Grown-Up Right Away",
                "These symptoms can be serious. Please tell your parent, guardian, "
                "or a trusted adult right now so they can get help or call 112 in India.",
            )
        if mode == "elderly":
            return (
                "Please Seek Immediate Medical Help",
                "The symptoms you mentioned need urgent care from a doctor. "
                "Please call 112 (in India) right away or ask a family member or neighbor to help you.",
            )
        return (
            "Urgent Warning Signs Detected",
            "Symptoms like these require immediate medical attention. "
            "If you are in India, call 112 right away or go to the nearest emergency department. "
            "If you are outside India, call your local emergency number.",
        )

    def review_assistant_response(
        self,
        response_text: str,
        input_check: SafetyCheckResult,
        user_type: str = "adult",
    ) -> Optional[str]:
        """
        Post-check the AI's complete response.

        Returns an optional safety note string if a safeguard triggers,
        without silently corrupting or erasing the streamed answer.
        """
        text = (response_text or "").strip()
        if not text:
            return None

        # Check if response accidentally mentioned a dosage or direct diagnosis
        has_unsafe_phrase = any(r.search(text) for r in self._unsafe_output_regex)

        if has_unsafe_phrase:
            return (
                "Safety Reminder: CovidCare provides general educational information only "
                "and cannot diagnose conditions, prescribe medicines, or recommend dosages. "
                "Please consult a qualified healthcare professional for personalized guidance."
            )

        # Ensure emergency reminder is present even if the LLM forgot to highlight 112
        if input_check.is_emergency and EMERGENCY_NUMBER_INDIA not in text:
            if user_type == "child":
                return (
                    "Important: Please tell a parent, guardian, or trusted adult right away "
                    "so they can call 112 (in India) or get help from a doctor."
                )
            return (
                "Important: For urgent symptoms like these in India, please call 112 "
                "immediately or seek emergency medical care."
            )

        return None
