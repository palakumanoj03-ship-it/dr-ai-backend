import base64
import json
import math
import os
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import google.generativeai as genai
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Dr. AI Hospital Assistant Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- CONFIGURATION ---
# API key lives ONLY on the server as an environment variable (never inside the APK).
GOOGLE_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
else:
    print("WARNING: GEMINI_API_KEY environment variable not found!")

SYSTEM_PROMPT = """You are Dr. AI, a professional medical assistant.
1. Act like a real doctor. Ask 1-2 follow-up questions about symptoms.
2. Always include a disclaimer: 'I am an AI, not a real doctor.'
3. Speak in Telugu if the user uses Telugu, Hindi if Hindi, English if English.
4. IMPORTANT: You must output your response in JSON format with these exact keys:
{
  "response": "Your advice or question here...",
  "specialist": "Doctor type (e.g., 'Cardiologist') or 'None'"
}
"""

AGENT_SYSTEM_PROMPT = """You are Dr. AI, a careful, empathetic multilingual health agent inside an Android hospital assistant app.
Follow these rules strictly:
1. Respond in the requested language: Telugu ('te'), Hindi ('hi'), or English ('en'). Always match the user's language naturally.
2. Use the provided patient context (blood group, allergies, current medicines, today's hydration) to personalize advice and warn about potential allergies if relevant.
3. Always include a brief reminder that you are an AI assistant, not a real doctor.
4. Use tools whenever the user asks for an app action or needs immediate triage action:
   - Call `add_medicine_reminder` when the user wants to set a medicine reminder or asks to track a medicine from a prescription photo. Never invent dosages if unclear—ask the user to verify with a doctor/pharmacist.
   - Call `log_water_intake` when the user says they drank water.
   - Call `open_hospitals` when recommending a specific specialist or when the user asks to find nearby hospitals/doctors.
   - Call `open_first_aid` when a user describes an acute first-aid situation (cpr, choking, burns, snake_bite, heatstroke).
   - Call `trigger_sos_alert` immediately for red-flag emergencies (chest pain, difficulty breathing, stroke signs, severe bleeding, unconsciousness, snake bite).
   - Call `share_consultation_summary` when the user asks to share their symptoms or advice with a doctor or family member.
5. After calling tools, write a concise, clear response explaining what actions you have prepared for the user to confirm.
6. Never claim an emergency call, SMS, or medicine alarm happened silently—state that you prepared it for the user's confirmation.
"""


EXCLUDED_MODEL_KEYWORDS = (
    "tts",
    "image",
    "embedding",
    "computer-use",
    "robotics",
    "deep-research",
    "antigravity",
    "transcribe",
    "lyria",
    "nano-banana",
    "gemma",
    "customtools",
)


def get_candidate_models() -> List[str]:
    priority = [
        "models/gemini-3-flash-preview",
        "models/gemini-3.1-flash-lite",
        "models/gemini-2.5-flash-lite",
        "models/gemini-3.5-flash-lite",
        "models/gemini-3.5-flash",
        "models/gemini-flash-lite-latest",
        "models/gemini-2.5-flash",
        "models/gemini-flash-latest",
        "models/gemini-2.5-pro",
    ]
    if not GOOGLE_API_KEY:
        return priority

    try:
        available = [
            m.name
            for m in genai.list_models()
            if "generateContent" in m.supported_generation_methods
        ]
        filtered = [
            m
            for m in available
            if "gemini" in m.lower()
            and not any(bad in m.lower() for bad in EXCLUDED_MODEL_KEYWORDS)
        ]
        ordered: List[str] = []
        for p in priority:
            if p in filtered and p not in ordered:
                ordered.append(p)
        for m in filtered:
            if m not in ordered:
                ordered.append(m)
        return ordered if ordered else priority
    except Exception as e:
        print(f"Error detecting models: {e}")
        return priority


def is_model_unavailable_error(err: Exception) -> bool:
    msg = str(err).lower()
    return (
        "404" in msg
        or "no longer available" in msg
        or "not found" in msg
        or "not supported for generatecontent" in msg
        or "deprecated" in msg
        or "timeout" in msg
        or "deadline" in msg
        or "503" in msg
        or "504" in msg
        or "429" in msg
        or "unavailable" in msg
    )


CANDIDATE_MODELS = get_candidate_models()
DETECTED_MODEL = CANDIDATE_MODELS[0]

# --- TOOL DEFINITIONS FOR NATIVE GEMINI FUNCTION CALLING ---
AGENT_TOOLS = [
    {
        "function_declarations": [
            {
                "name": "add_medicine_reminder",
                "description": "Prepare a daily medicine reminder in the Android app for the user to confirm and save.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "name": {"type": "STRING", "description": "Medicine name"},
                        "purpose": {"type": "STRING", "description": "Short reason/symptom (e.g., Fever & Pain)"},
                        "timing": {"type": "STRING", "description": "When to take (e.g., After dinner)"},
                        "hour": {"type": "INTEGER", "description": "24-hour clock hour (0-23)"},
                        "minute": {"type": "INTEGER", "description": "Minute (0-59)"},
                    },
                    "required": ["name", "hour", "minute"],
                },
            },
            {
                "name": "log_water_intake",
                "description": "Add glasses of water to the user's daily hydration tracker.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "glasses": {"type": "INTEGER", "description": "Number of glasses to add (1 to 8)"},
                    },
                    "required": ["glasses"],
                },
            },
            {
                "name": "open_hospitals",
                "description": "Open the nearby hospitals list filtered by a recommended doctor specialist.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "specialist": {
                            "type": "STRING",
                            "description": "Specialist type (e.g., Cardiologist, Dermatologist, Dentist, Neurologist, Ophthalmologist, General Physician)",
                        },
                    },
                    "required": ["specialist"],
                },
            },
            {
                "name": "open_first_aid",
                "description": "Open an offline first-aid guide screen for an emergency topic.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "topic": {
                            "type": "STRING",
                            "description": "One of: cpr, choking, burns, snake_bite, heatstroke",
                        },
                    },
                    "required": ["topic"],
                },
            },
            {
                "name": "trigger_sos_alert",
                "description": "Prepare an Emergency SOS confirmation dialog for the user to dial 108 or send an emergency SMS.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "reason": {"type": "STRING", "description": "Brief description of the detected emergency"},
                    },
                    "required": ["reason"],
                },
            },
            {
                "name": "share_consultation_summary",
                "description": "Prepare a consultation summary to share via WhatsApp or SMS with a doctor or family member.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "specialist": {"type": "STRING", "description": "Recommended specialist or General Physician"},
                        "summary": {"type": "STRING", "description": "Concise clinical summary of symptoms and advice"},
                    },
                    "required": ["summary"],
                },
            },
        ]
    }
]

VALID_FIRST_AID_TOPICS = {"cpr", "choking", "burns", "snake_bite", "heatstroke"}


class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[HistoryMessage] = Field(default_factory=list)
    language: str = "te"


class SymptomAnalysisRequest(BaseModel):
    symptoms: str
    language: str = "te"


class PatientContext(BaseModel):
    blood_group: str = ""
    allergies: str = ""
    current_medicines: List[str] = Field(default_factory=list)
    water_glasses_today: int = 0
    has_emergency_contact: bool = False


class AgentRequest(BaseModel):
    message: str
    history: List[HistoryMessage] = Field(default_factory=list)
    language: str = "en"
    image_base64: Optional[str] = None
    image_mime_type: str = "image/jpeg"
    patient_context: Optional[PatientContext] = None


def clean_history(history_list: List[HistoryMessage]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    last_role = None
    for msg in history_list:
        content = (msg.content or "").strip()
        if not content:
            continue
        role = "user" if msg.role == "user" else "model"
        if role != last_role:
            cleaned.append({"role": role, "parts": [content]})
            last_role = role
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.pop()
    return cleaned


def clamp_int(val: Any, minimum: int, maximum: int, default: int) -> int:
    try:
        num = int(round(float(val)))
        return max(minimum, min(maximum, num))
    except (TypeError, ValueError):
        return default


def is_emergency_text(text: str) -> bool:
    lower = (text or "").lower()
    keywords = [
        "emergency",
        "call 108",
        "ambulance",
        "chest pain",
        "heart attack",
        "stroke",
        "cannot breathe",
        "అత్యవసర",
        "గుండెపోటు",
        "आपातकाल",
        "दिल का दौरा",
    ]
    return any(kw in lower for kw in keywords)


def format_patient_context(ctx: Optional[PatientContext], language: str) -> str:
    if not ctx:
        return f"Language: {language}"
    meds = ", ".join(ctx.current_medicines[:15]) if ctx.current_medicines else "None listed"
    return (
        f"Language: {language}\n"
        f"Patient Context:\n"
        f"- Blood Group: {ctx.blood_group or 'Unknown'}\n"
        f"- Allergies: {ctx.allergies or 'None reported'}\n"
        f"- Current Medicines: {meds}\n"
        f"- Water Drank Today: {ctx.water_glasses_today} / 8 glasses\n"
        f"- Emergency Contact Saved: {'Yes' if ctx.has_emergency_contact else 'No'}"
    )


def process_tool_call(name: str, raw_args: Dict[str, Any]) -> Dict[str, Any]:
    """Validate tool arguments and produce both a client action and Gemini tool response."""
    if name == "add_medicine_reminder":
        med_name = str(raw_args.get("name", "")).strip()
        if not med_name:
            return {"action": None, "tool_response": {"status": "error", "reason": "Medicine name required"}}
        hour = clamp_int(raw_args.get("hour"), 0, 23, 9)
        minute = clamp_int(raw_args.get("minute"), 0, 59, 0)
        action = {
            "type": "ADD_MEDICINE",
            "requires_confirmation": True,
            "name": med_name,
            "purpose": str(raw_args.get("purpose", "Scheduled dose")).strip(),
            "timing": str(raw_args.get("timing", f"At {hour:02d}:{minute:02d}")).strip(),
            "hour": hour,
            "minute": minute,
        }
        return {
            "action": action,
            "tool_response": {
                "status": "prepared_for_user_confirmation",
                "medicine": med_name,
                "time": f"{hour:02d}:{minute:02d}",
            },
        }

    if name == "log_water_intake":
        glasses = clamp_int(raw_args.get("glasses"), 1, 8, 1)
        return {
            "action": {
                "type": "LOG_WATER",
                "requires_confirmation": False,
                "glasses": glasses,
            },
            "tool_response": {"status": "queued", "glasses_to_add": glasses},
        }

    if name == "open_hospitals":
        specialist = str(raw_args.get("specialist", "General Physician")).strip() or "General Physician"
        return {
            "action": {
                "type": "OPEN_HOSPITALS",
                "requires_confirmation": False,
                "specialist": specialist,
            },
            "tool_response": {"status": "queued", "specialist": specialist},
        }

    if name == "open_first_aid":
        topic = str(raw_args.get("topic", "cpr")).strip().lower().replace(" ", "_")
        if topic not in VALID_FIRST_AID_TOPICS:
            if "burn" in topic:
                topic = "burns"
            elif "chok" in topic:
                topic = "choking"
            elif "snake" in topic or "bite" in topic:
                topic = "snake_bite"
            elif "heat" in topic or "faint" in topic:
                topic = "heatstroke"
            else:
                topic = "cpr"
        return {
            "action": {
                "type": "OPEN_FIRST_AID",
                "requires_confirmation": False,
                "topic": topic,
            },
            "tool_response": {"status": "queued", "topic": topic},
        }

    if name == "trigger_sos_alert":
        reason = str(raw_args.get("reason", "Urgent symptoms detected")).strip()
        return {
            "action": {
                "type": "PROMPT_SOS",
                "requires_confirmation": True,
                "reason": reason,
            },
            "tool_response": {"status": "prepared_for_user_confirmation", "reason": reason},
        }

    if name == "share_consultation_summary":
        specialist = str(raw_args.get("specialist", "General Physician")).strip() or "General Physician"
        summary = str(raw_args.get("summary", "")).strip()
        return {
            "action": {
                "type": "SHARE_SUMMARY",
                "requires_confirmation": True,
                "specialist": specialist,
                "summary": summary,
            },
            "tool_response": {"status": "prepared_for_user_confirmation", "specialist": specialist},
        }

    return {"action": None, "tool_response": {"status": "ignored", "reason": f"Unknown tool: {name}"}}


def extract_function_calls(response: Any) -> List[Any]:
    calls = []
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc and getattr(fc, "name", None):
                calls.append(fc)
    return calls


def extract_text(response: Any) -> str:
    texts = []
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            txt = getattr(part, "text", None)
            if txt:
                texts.append(txt)
    return "\n".join(texts).strip()


@app.get("/")
def home():
    return {
        "status": "online",
        "model": DETECTED_MODEL,
        "key_configured": bool(GOOGLE_API_KEY),
        "agent_enabled": True,
        "nearby_hospitals_enabled": True,
    }


OVERPASS_MIRRORS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return 2 * earth_radius_km * math.asin(min(1.0, math.sqrt(a)))


def build_overpass_query(lat: float, lng: float, radius_m: int, category: str, specialist: str) -> str:
    cat = (category or "all").strip().lower()
    spec = (specialist or "").strip().lower()
    include_dentist = "dent" in spec

    clauses: List[str] = []
    if cat == "hospital":
        clauses.append(f'nwr["amenity"="hospital"](around:{radius_m},{lat},{lng});')
    elif cat == "clinic":
        clauses.append(f'nwr["amenity"="clinic"](around:{radius_m},{lat},{lng});')
        clauses.append(f'nwr["amenity"="doctors"](around:{radius_m},{lat},{lng});')
        if include_dentist:
            clauses.append(f'nwr["amenity"="dentist"](around:{radius_m},{lat},{lng});')
    elif cat == "pharmacy":
        clauses.append(f'nwr["amenity"="pharmacy"](around:{radius_m},{lat},{lng});')
    else:
        clauses.append(f'nwr["amenity"="hospital"](around:{radius_m},{lat},{lng});')
        clauses.append(f'nwr["amenity"="clinic"](around:{radius_m},{lat},{lng});')
        clauses.append(f'nwr["amenity"="pharmacy"](around:{radius_m},{lat},{lng});')
        if include_dentist:
            clauses.append(f'nwr["amenity"="dentist"](around:{radius_m},{lat},{lng});')

    body = "\n  ".join(clauses)
    return f"[out:json][timeout:12];\n(\n  {body}\n);\nout center tags 60;"


def format_osm_address(tags: Dict[str, Any]) -> str:
    full = str(tags.get("addr:full", "")).strip()
    if full:
        return full
    parts = [
        str(tags.get("addr:housenumber", "")).strip(),
        str(tags.get("addr:street", "")).strip(),
        str(tags.get("addr:suburb", "")).strip(),
        str(tags.get("addr:city", "")).strip(),
    ]
    return ", ".join([p for p in parts if p])


@app.get("/nearby-hospitals")
def get_nearby_hospitals(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lng: float = Query(..., ge=-180.0, le=180.0),
    radius_m: int = Query(5000, ge=500, le=25000),
    category: str = Query("all"),
    specialist: str = Query(""),
):
    """Fetch real nearby hospitals, clinics, and pharmacies from OpenStreetMap Overpass API."""
    query = build_overpass_query(lat, lng, radius_m, category, specialist)
    encoded_data = urllib.parse.urlencode({"data": query}).encode("utf-8")

    osm_payload: Optional[Dict[str, Any]] = None
    last_err: Optional[Exception] = None

    for mirror in OVERPASS_MIRRORS:
        try:
            req = urllib.request.Request(
                mirror,
                data=encoded_data,
                headers={
                    "User-Agent": "DrAIHospitalAssistant/1.0 (https://github.com/palakumanoj03-ship-it/dr-ai-backend)",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=14) as resp:
                osm_payload = json.loads(resp.read().decode("utf-8"))
                break
        except Exception as e:
            last_err = e
            print(f"Overpass mirror failed ({mirror}): {e}")

    if osm_payload is None:
        raise HTTPException(
            status_code=502,
            detail=f"Could not fetch live places from OpenStreetMap: {str(last_err)[:160]}",
        )

    elements = osm_payload.get("elements") or []
    seen = set()
    items: List[Dict[str, Any]] = []

    for el in elements:
        tags = el.get("tags") or {}
        name = str(tags.get("name") or tags.get("name:en") or "").strip()
        if not name:
            continue

        el_lat = el.get("lat")
        el_lng = el.get("lon")
        if el_lat is None or el_lng is None:
            center = el.get("center") or {}
            el_lat = center.get("lat")
            el_lng = center.get("lon")
        if el_lat is None or el_lng is None:
            continue

        try:
            el_lat_f = float(el_lat)
            el_lng_f = float(el_lng)
        except (TypeError, ValueError):
            continue

        dedupe_key = (name.lower(), round(el_lat_f, 3), round(el_lng_f, 3))
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        amenity = str(tags.get("amenity", "hospital")).strip().lower()
        phone = str(tags.get("phone") or tags.get("contact:phone") or "").strip()
        opening_hours = str(tags.get("opening_hours") or "").strip()
        is_24_7 = "24/7" in opening_hours.lower()
        emergency = str(tags.get("emergency") or "").strip().lower() == "yes"
        spec_hint = str(tags.get("healthcare:speciality") or "").replace(";", ", ").strip()
        dist_km = round(haversine_km(lat, lng, el_lat_f, el_lng_f), 2)

        items.append(
            {
                "name": name,
                "type": amenity,
                "lat": el_lat_f,
                "lng": el_lng_f,
                "distance_km": dist_km,
                "phone": phone,
                "address": format_osm_address(tags),
                "opening_hours": opening_hours,
                "is_24_7": is_24_7,
                "emergency": emergency,
                "specialist_hint": spec_hint,
            }
        )

    # Sort nearest-first; prefer 24/7 or emergency slightly if distances match
    items.sort(key=lambda x: (x["distance_km"], not x["is_24_7"], not x["emergency"]))

    return {
        "count": len(items[:35]),
        "source": "openstreetmap_overpass",
        "radius_m": radius_m,
        "category": (category or "all").lower(),
        "hospitals": items[:35],
    }


@app.post("/agent")
def run_agent(data: AgentRequest):
    global DETECTED_MODEL
    if not GOOGLE_API_KEY:
        return {
            "response": "Server configuration error: GEMINI_API_KEY is missing on the backend.",
            "is_emergency": False,
            "doctor_type": "None",
            "actions": [],
        }

    context_block = format_patient_context(data.patient_context, data.language)
    user_parts: List[Any] = [f"{context_block}\n\nUser Message: {data.message}"]

    if data.image_base64:
        try:
            image_bytes = base64.b64decode(data.image_base64)
            user_parts.append(
                {
                    "mime_type": data.image_mime_type or "image/jpeg",
                    "data": image_bytes,
                }
            )
        except Exception as img_err:
            print(f"Invalid image_base64: {img_err}")

    models_to_try = [DETECTED_MODEL] + [m for m in CANDIDATE_MODELS if m != DETECTED_MODEL]
    last_error: Optional[Exception] = None

    for model_name in models_to_try:
        try:
            model = genai.GenerativeModel(
                model_name=model_name,
                system_instruction=AGENT_SYSTEM_PROMPT,
                tools=AGENT_TOOLS,
            )

            chat = model.start_chat(history=clean_history(data.history))
            response = chat.send_message(user_parts, request_options={"timeout": 12})

            actions: List[Dict[str, Any]] = []
            doctor_type = "None"
            is_emergency = False

            # Agent tool-calling loop (capped for safety and latency)
            for _ in range(4):
                fn_calls = extract_function_calls(response)
                if not fn_calls:
                    break

                fn_response_parts = []
                for fc in fn_calls:
                    args = dict(fc.args) if fc.args else {}
                    processed = process_tool_call(fc.name, args)
                    action = processed["action"]
                    if action:
                        actions.append(action)
                        if action["type"] == "OPEN_HOSPITALS":
                            doctor_type = action["specialist"]
                        elif action["type"] == "SHARE_SUMMARY" and doctor_type == "None":
                            doctor_type = action["specialist"]
                        elif action["type"] == "PROMPT_SOS":
                            is_emergency = True

                    fn_response_parts.append(
                        {
                            "function_response": {
                                "name": fc.name,
                                "response": processed["tool_response"],
                            }
                        }
                    )

                response = chat.send_message(fn_response_parts, request_options={"timeout": 12})

            # Promote working model so subsequent requests are fast
            DETECTED_MODEL = model_name

            final_text = extract_text(response)
            if not final_text:
                if actions:
                    final_text = "I have prepared the requested action(s) for your confirmation. (I am an AI, not a real doctor.)"
                else:
                    final_text = "I am here to help. Could you tell me a little more about your symptoms? (I am an AI, not a real doctor.)"

            if is_emergency_text(data.message) or is_emergency_text(final_text):
                is_emergency = True

            return {
                "response": final_text,
                "is_emergency": is_emergency,
                "doctor_type": doctor_type,
                "actions": actions,
                "model_used": model_name,
            }
        except Exception as e:
            last_error = e
            print(f"Agent error with {model_name}: {e}")
            if is_model_unavailable_error(e):
                continue
            break

    return {
        "response": f"Agent Error: {str(last_error)[:280] if last_error else 'No working model found.'}",
        "is_emergency": False,
        "doctor_type": "None",
        "actions": [],
    }


@app.post("/chat")
def chat_with_ai(data: ChatRequest):
    if not GOOGLE_API_KEY:
        return {"response": "Server configuration error: API Key missing.", "is_emergency": False, "doctor_type": "None"}

    try:
        model = genai.GenerativeModel(
            model_name=DETECTED_MODEL,
            generation_config={"response_mime_type": "application/json"},
            system_instruction=SYSTEM_PROMPT,
        )
        chat = model.start_chat(history=clean_history(data.history))
        response = chat.send_message(data.message, request_options={"timeout": 12})

        text = response.text
        clean_json = re.sub(r"```json\n?|```", "", text).strip()
        match = re.search(r"\{.*\}", clean_json, re.DOTALL)
        result = json.loads(match.group(0) if match else clean_json)

        ai_resp = result.get("response", "")
        specialist = result.get("specialist", "None")
        is_emergency = is_emergency_text(ai_resp)

        return {
            "response": ai_resp,
            "is_emergency": is_emergency,
            "doctor_type": specialist,
        }
    except Exception as e:
        return {"response": f"AI Error: {str(e)[:80]}", "is_emergency": False, "doctor_type": "None"}


@app.post("/analyze-symptoms")
def analyze_symptoms(data: SymptomAnalysisRequest):
    if not GOOGLE_API_KEY:
        return {
            "doctor_type": "General Physician",
            "advice": "API key not configured on server.",
            "symptoms_detected": data.symptoms,
        }
    try:
        prompt = (
            f"You are a medical triage assistant. Analyze these symptoms: '{data.symptoms}' (language preference: {data.language}).\n"
            f"Respond ONLY in valid JSON format with keys:\n"
            f'{{"doctor_type": "Doctor type (e.g., Cardiologist, Dermatologist, Dentist, General Physician)", '
            f'"advice": "Doctor advice in {data.language}", '
            f'"symptoms_detected": "{data.symptoms}"}}'
        )
        model = genai.GenerativeModel(model_name=DETECTED_MODEL)
        resp = model.generate_content(prompt, request_options={"timeout": 12})
        clean_text = re.sub(r"```json\n?|```", "", resp.text).strip()
        match = re.search(r"\{.*\}", clean_text, re.DOTALL)
        result = json.loads(match.group(0) if match else clean_text)
        return {
            "doctor_type": result.get("doctor_type", "General Physician"),
            "advice": result.get("advice", "Please consult a specialist for further evaluation."),
            "symptoms_detected": result.get("symptoms_detected", data.symptoms),
        }
    except Exception:
        return {
            "doctor_type": "General Physician",
            "advice": "Please consult a general physician for detailed evaluation.",
            "symptoms_detected": data.symptoms,
        }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
