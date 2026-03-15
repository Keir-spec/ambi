"""
RapidAid EMS — AI Triage & Dispatch API
FastAPI + scikit-learn Bayesian/ML triage model

Endpoints:
  POST /triage/assess       — Analyze symptoms, return category + dispatch recommendation
  POST /triage/chat         — Conversational triage (multi-turn NLP)
  GET  /triage/categories   — List all emergency categories
  GET  /ambulance/nearest   — Get nearest available ambulances by category
  POST /dispatch/confirm    — Confirm and create a dispatch record

Run:
  pip install fastapi uvicorn scikit-learn numpy pydantic
  uvicorn ai_triage_api:app --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import uuid
from datetime import datetime
from enum import Enum


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RapidAid EMS — AI Triage API",
    description="AI-driven emergency triage and ambulance dispatch for pre-hospital care",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Enums & constants
# ---------------------------------------------------------------------------

class EmergencyCategory(str, Enum):
    CARDIAC         = "cardiac"
    TRAUMA          = "trauma"
    MATERNITY       = "maternity"
    SEIZURE         = "seizure"
    PEDIATRIC       = "pediatric"
    STROKE          = "stroke"
    RESPIRATORY     = "respiratory"
    TRANSPORT       = "transport"
    UNKNOWN         = "unknown"

class AmbulanceType(str, Enum):
    ALS  = "ALS"   # Advanced Life Support
    BLS  = "BLS"   # Basic Life Support
    PT   = "PT"    # Patient Transport

class DispatchPriority(str, Enum):
    CRITICAL = "critical"   # Life-threatening, immediate dispatch
    HIGH     = "high"       # Urgent, dispatch within 2 min
    MEDIUM   = "medium"     # Semi-urgent
    LOW      = "low"        # Scheduled transport


# Category → dispatch rules (ambulance type, priority, key equipment)
DISPATCH_RULES: dict = {
    EmergencyCategory.CARDIAC: {
        "ambulance_type": AmbulanceType.ALS,
        "priority":       DispatchPriority.CRITICAL,
        "equipment":      ["ECG monitor", "defibrillator", "ACLS drugs", "oxygen"],
        "hospital_alert": "Cath lab standby",
        "description":    "Suspected cardiac event. ALS with defibrillator required.",
    },
    EmergencyCategory.STROKE: {
        "ambulance_type": AmbulanceType.ALS,
        "priority":       DispatchPriority.CRITICAL,
        "equipment":      ["Stroke assessment kit", "IV access", "oxygen", "glucometer"],
        "hospital_alert": "Stroke team standby, CT scan pre-arranged",
        "description":    "Possible stroke detected. Immediate ALS and stroke protocol.",
    },
    EmergencyCategory.TRAUMA: {
        "ambulance_type": AmbulanceType.ALS,
        "priority":       DispatchPriority.CRITICAL,
        "equipment":      ["Spinal board", "trauma kit", "bleeding control", "IV fluids"],
        "hospital_alert": "Trauma bay standby",
        "description":    "Trauma case. Spinal immobilization and hemorrhage control needed.",
    },
    EmergencyCategory.MATERNITY: {
        "ambulance_type": AmbulanceType.ALS,
        "priority":       DispatchPriority.HIGH,
        "equipment":      ["Delivery kit", "fetal heart monitor", "neonatal resuscitation kit"],
        "hospital_alert": "OB/GYN on standby",
        "description":    "Obstetric emergency. ALS with neonatal care equipment.",
    },
    EmergencyCategory.SEIZURE: {
        "ambulance_type": AmbulanceType.BLS,
        "priority":       DispatchPriority.HIGH,
        "equipment":      ["Suction device", "airway adjuncts", "benzodiazepines", "oxygen"],
        "hospital_alert": "Neurology team alert",
        "description":    "Seizure reported. BLS or ALS with airway management.",
    },
    EmergencyCategory.PEDIATRIC: {
        "ambulance_type": AmbulanceType.ALS,
        "priority":       DispatchPriority.HIGH,
        "equipment":      ["Pediatric ALS kit", "size-specific airway", "pediatric dosing tool"],
        "hospital_alert": "Pediatric emergency team alert",
        "description":    "Pediatric emergency. Child-specific ALS unit required.",
    },
    EmergencyCategory.RESPIRATORY: {
        "ambulance_type": AmbulanceType.BLS,
        "priority":       DispatchPriority.HIGH,
        "equipment":      ["Nebulizer", "oxygen", "bronchodilators", "pulse oximeter"],
        "hospital_alert": "Respiratory team alert",
        "description":    "Respiratory distress. BLS with oxygen therapy.",
    },
    EmergencyCategory.TRANSPORT: {
        "ambulance_type": AmbulanceType.PT,
        "priority":       DispatchPriority.LOW,
        "equipment":      ["Basic first aid", "stretcher", "communication device"],
        "hospital_alert": None,
        "description":    "Non-emergency patient transport.",
    },
    EmergencyCategory.UNKNOWN: {
        "ambulance_type": AmbulanceType.BLS,
        "priority":       DispatchPriority.MEDIUM,
        "equipment":      ["Basic first aid", "oxygen", "AED"],
        "hospital_alert": None,
        "description":    "Category unclear. BLS dispatched, triage on arrival.",
    },
}


# ---------------------------------------------------------------------------
# Synthetic training data for the Naive Bayes triage classifier
# ---------------------------------------------------------------------------

TRAINING_DATA = [
    # (symptom_text, category)
    ("chest pain radiating arm jaw shortness breath sweating", EmergencyCategory.CARDIAC),
    ("crushing chest pain left arm numbness cold sweat", EmergencyCategory.CARDIAC),
    ("heart attack palpitations irregular heartbeat", EmergencyCategory.CARDIAC),
    ("cardiac arrest not breathing no pulse", EmergencyCategory.CARDIAC),
    ("defibrillator needed CPR heart stopped", EmergencyCategory.CARDIAC),

    ("sudden face drooping arm weakness slurred speech", EmergencyCategory.STROKE),
    ("stroke symptoms one side paralysis unable to speak", EmergencyCategory.STROKE),
    ("sudden severe headache confusion vision loss", EmergencyCategory.STROKE),
    ("numbness face speech difficulty balance loss", EmergencyCategory.STROKE),

    ("road accident bleeding head injury unconscious", EmergencyCategory.TRAUMA),
    ("fall from height spinal injury broken bone", EmergencyCategory.TRAUMA),
    ("stab wound gunshot bleeding profusely", EmergencyCategory.TRAUMA),
    ("car crash multiple injuries trauma", EmergencyCategory.TRAUMA),

    ("pregnant labour contractions water broke delivery", EmergencyCategory.MATERNITY),
    ("pregnancy complication bleeding maternal emergency", EmergencyCategory.MATERNITY),
    ("premature birth neonatal emergency preterm labour", EmergencyCategory.MATERNITY),

    ("seizure convulsions shaking epilepsy unresponsive", EmergencyCategory.SEIZURE),
    ("status epilepticus prolonged seizure not stopping", EmergencyCategory.SEIZURE),
    ("fits jerking movements foaming mouth", EmergencyCategory.SEIZURE),

    ("child infant baby fever breathing difficulty pediatric", EmergencyCategory.PEDIATRIC),
    ("newborn not breathing infant choking", EmergencyCategory.PEDIATRIC),
    ("toddler allergic reaction swelling rash", EmergencyCategory.PEDIATRIC),

    ("breathing difficulty asthma attack wheezing", EmergencyCategory.RESPIRATORY),
    ("shortness of breath unable to breathe lungs", EmergencyCategory.RESPIRATORY),
    ("choking obstruction airway blocked", EmergencyCategory.RESPIRATORY),

    ("routine transfer dialysis planned appointment", EmergencyCategory.TRANSPORT),
    ("discharge from hospital need transport", EmergencyCategory.TRANSPORT),
    ("non-emergency transfer scheduled", EmergencyCategory.TRANSPORT),
]


# ---------------------------------------------------------------------------
# ML Model — Naive Bayes classifier (Bayesian triage)
# ---------------------------------------------------------------------------

class TriageMLModel:
    """
    Bayesian triage classifier.
    Uses TF-IDF features + Multinomial Naive Bayes.
    In production, replace with a fine-tuned transformer (e.g. IndicBERT for Hindi/Marathi).
    """

    def __init__(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf",   MultinomialNB(alpha=0.5)),
        ])
        self.label_encoder = LabelEncoder()
        self._train()

    def _train(self):
        texts  = [text for text, _ in TRAINING_DATA]
        labels = [cat.value for _, cat in TRAINING_DATA]
        self.label_encoder.fit(labels)
        y = self.label_encoder.transform(labels)
        self.pipeline.fit(texts, y)

    def predict(self, symptom_text: str) -> tuple[str, float]:
        """Return (predicted_category, confidence_score)."""
        proba = self.pipeline.predict_proba([symptom_text])[0]
        top_idx = int(np.argmax(proba))
        confidence = float(proba[top_idx])
        category = self.label_encoder.inverse_transform([top_idx])[0]
        return category, confidence

    def predict_top3(self, symptom_text: str) -> list[dict]:
        """Return top-3 most likely categories with probabilities."""
        proba = self.pipeline.predict_proba([symptom_text])[0]
        top3_idx = np.argsort(proba)[::-1][:3]
        results = []
        for idx in top3_idx:
            cat = self.label_encoder.inverse_transform([int(idx)])[0]
            results.append({"category": cat, "probability": round(float(proba[idx]), 4)})
        return results


# Instantiate model at startup
triage_model = TriageMLModel()


# ---------------------------------------------------------------------------
# Conversational triage engine
# ---------------------------------------------------------------------------

# Questions to ask per category after initial classification
FOLLOWUP_QUESTIONS: dict[str, list[str]] = {
    EmergencyCategory.CARDIAC: [
        "Is the patient conscious and breathing?",
        "Is the chest pain radiating to the left arm or jaw?",
        "Does the patient have a history of heart disease?",
    ],
    EmergencyCategory.STROKE: [
        "Can the patient smile symmetrically?",
        "Can the patient raise both arms?",
        "Is speech slurred or confused?",
    ],
    EmergencyCategory.TRAUMA: [
        "Is there visible heavy bleeding?",
        "Is the patient conscious?",
        "Is there possible spinal injury (fall from height, road accident)?",
    ],
    EmergencyCategory.MATERNITY: [
        "How many weeks pregnant is the patient?",
        "How frequent are the contractions?",
        "Is there heavy bleeding or fluid leakage?",
    ],
    EmergencyCategory.SEIZURE: [
        "Has the seizure stopped or is it ongoing?",
        "Does the patient have a known seizure disorder?",
        "Is the patient breathing normally now?",
    ],
    EmergencyCategory.PEDIATRIC: [
        "How old is the child?",
        "Is the child breathing?",
        "Is the child conscious and responsive?",
    ],
    EmergencyCategory.RESPIRATORY: [
        "Is the patient able to speak in full sentences?",
        "Does the patient have a history of asthma or COPD?",
        "Are the lips or fingertips turning blue?",
    ],
    EmergencyCategory.TRANSPORT: [
        "What is the destination hospital or facility?",
        "Does the patient require wheelchair or stretcher?",
        "Any medical equipment needed during transport?",
    ],
}


# ---------------------------------------------------------------------------
# Mock ambulance fleet (in production: query real-time DB / Redis)
# ---------------------------------------------------------------------------

MOCK_FLEET = [
    {"unit_id": "ALS-07", "type": AmbulanceType.ALS, "lat": 18.629, "lng": 73.795,
     "eta_minutes": 4, "paramedic": "Rajan Patil", "rating": 4.9, "available": True},
    {"unit_id": "ALS-12", "type": AmbulanceType.ALS, "lat": 18.633, "lng": 73.800,
     "eta_minutes": 7, "paramedic": "Priya Desai",  "rating": 4.8, "available": True},
    {"unit_id": "BLS-14", "type": AmbulanceType.BLS, "lat": 18.625, "lng": 73.810,
     "eta_minutes": 6, "paramedic": "Suresh Naik",  "rating": 4.7, "available": True},
    {"unit_id": "BLS-03", "type": AmbulanceType.BLS, "lat": 18.640, "lng": 73.788,
     "eta_minutes": 9, "paramedic": "Meera Joshi",  "rating": 4.6, "available": True},
    {"unit_id": "PT-02",  "type": AmbulanceType.PT,  "lat": 18.620, "lng": 73.820,
     "eta_minutes": 12, "paramedic": "Amit Pawar",   "rating": 4.5, "available": True},
]


def get_nearest_for_category(category: str, limit: int = 3) -> list[dict]:
    """Filter fleet by required ambulance type and return nearest units."""
    required_type = DISPATCH_RULES.get(category, {}).get("ambulance_type", AmbulanceType.BLS)
    # Include ALS units for BLS calls (ALS can do BLS work)
    if required_type == AmbulanceType.BLS:
        valid_types = [AmbulanceType.ALS, AmbulanceType.BLS]
    elif required_type == AmbulanceType.ALS:
        valid_types = [AmbulanceType.ALS]
    else:
        valid_types = [AmbulanceType.PT, AmbulanceType.BLS]

    filtered = [u for u in MOCK_FLEET if u["type"] in valid_types and u["available"]]
    filtered.sort(key=lambda u: u["eta_minutes"])
    return filtered[:limit]


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class SymptomInput(BaseModel):
    symptoms: str = Field(..., description="Free-text symptom description from user or call handler")
    patient_age: Optional[int] = Field(None, description="Patient age in years")
    is_conscious: Optional[bool] = Field(None, description="Is the patient conscious?")
    location_lat: Optional[float] = Field(None, description="Patient latitude")
    location_lng: Optional[float] = Field(None, description="Patient longitude")
    abha_id: Optional[str] = Field(None, description="ABHA health account ID for record retrieval")

    model_config = {"json_schema_extra": {"example": {
        "symptoms": "chest pain radiating to left arm, sweating, shortness of breath",
        "patient_age": 58,
        "is_conscious": True,
        "location_lat": 18.628,
        "location_lng": 73.798,
        "abha_id": "ABHA-1234-5678"
    }}}


class ChatMessage(BaseModel):
    session_id: str = Field(..., description="Unique session ID for multi-turn conversation")
    message: str   = Field(..., description="User message text")

    model_config = {"json_schema_extra": {"example": {
        "session_id": "sess_abc123",
        "message": "Yes, the pain is in the left arm"
    }}}


class DispatchConfirm(BaseModel):
    triage_id: str
    unit_id: str
    pickup_lat: float
    pickup_lng: float
    destination_hospital: str
    payment_method: Optional[str] = "digital"


# ---------------------------------------------------------------------------
# In-memory session store (use Redis in production)
# ---------------------------------------------------------------------------

triage_sessions: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    return {"service": "RapidAid EMS AI Triage API", "status": "operational", "version": "1.0.0"}


@app.get("/triage/categories", tags=["Triage"])
def list_categories():
    """Return all emergency categories with dispatch rules."""
    return {
        cat.value: {
            "ambulance_type": rules["ambulance_type"],
            "priority":       rules["priority"],
            "equipment":      rules["equipment"],
            "description":    rules["description"],
        }
        for cat, rules in DISPATCH_RULES.items()
    }


@app.post("/triage/assess", tags=["Triage"])
def assess_symptoms(input: SymptomInput):
    """
    Core AI triage endpoint.
    Classifies symptoms using the Naive Bayes model and returns:
    - Emergency category + confidence
    - Top-3 differential categories
    - Recommended ambulance type and priority
    - Nearest available units
    - Follow-up questions for confirmation
    """
    symptom_text = input.symptoms.lower().strip()

    # Pediatric override: if age < 12 and not explicitly labeled
    if input.patient_age and input.patient_age < 12:
        symptom_text += " child pediatric infant"

    # Run Bayesian classifier
    predicted_category, confidence = triage_model.predict(symptom_text)
    top3 = triage_model.predict_top3(symptom_text)

    # If confidence is too low, flag for human dispatcher review
    needs_human_review = confidence < 0.45

    rules   = DISPATCH_RULES.get(predicted_category, DISPATCH_RULES[EmergencyCategory.UNKNOWN])
    nearest = get_nearest_for_category(predicted_category)
    followup = FOLLOWUP_QUESTIONS.get(predicted_category, ["Can you describe the symptoms in more detail?"])

    triage_id = f"TRG-{uuid.uuid4().hex[:8].upper()}"
    timestamp = datetime.utcnow().isoformat() + "Z"

    return {
        "triage_id":          triage_id,
        "timestamp":          timestamp,
        "predicted_category": predicted_category,
        "confidence":         round(confidence, 4),
        "confidence_label":   "high" if confidence > 0.7 else "medium" if confidence > 0.45 else "low",
        "top3_categories":    top3,
        "needs_human_review": needs_human_review,
        "dispatch": {
            "priority":        rules["priority"],
            "ambulance_type":  rules["ambulance_type"],
            "equipment":       rules["equipment"],
            "hospital_alert":  rules["hospital_alert"],
            "description":     rules["description"],
        },
        "nearest_units":      nearest,
        "followup_questions": followup[:2],
        "abha_id":            input.abha_id,
    }


@app.post("/triage/chat", tags=["Triage"])
def conversational_triage(msg: ChatMessage):
    """
    Multi-turn conversational triage assistant.
    Maintains session state across messages.
    Each response includes the next follow-up question.
    """
    session_id = msg.session_id

    # Create new session if needed
    if session_id not in triage_sessions:
        triage_sessions[session_id] = {
            "messages": [],
            "category": None,
            "question_index": 0,
            "created_at": datetime.utcnow().isoformat(),
        }

    session = triage_sessions[session_id]
    session["messages"].append({"role": "user", "content": msg.message})

    # First message: classify symptoms
    if len(session["messages"]) == 1:
        category, confidence = triage_model.predict(msg.message.lower())
        session["category"] = category
        session["question_index"] = 0
        questions = FOLLOWUP_QUESTIONS.get(category, ["Can you describe the situation?"])
        next_question = questions[0] if questions else "Please describe any other symptoms."
        reply = (
            f"I've assessed your description as a possible {category.replace('_', ' ')} emergency "
            f"(confidence: {int(confidence * 100)}%). "
            f"{next_question}"
        )
    else:
        # Follow-up questions
        category = session["category"] or EmergencyCategory.UNKNOWN
        questions = FOLLOWUP_QUESTIONS.get(category, [])
        q_idx = session["question_index"] + 1
        session["question_index"] = q_idx

        if q_idx < len(questions):
            reply = questions[q_idx]
        else:
            # All questions answered: provide final recommendation
            rules  = DISPATCH_RULES.get(category, DISPATCH_RULES[EmergencyCategory.UNKNOWN])
            nearest = get_nearest_for_category(category)
            unit   = nearest[0] if nearest else None
            reply = (
                f"Thank you. Based on your responses, I'm dispatching "
                f"{rules['ambulance_type']} unit"
                + (f" {unit['unit_id']} (ETA {unit['eta_minutes']} min)" if unit else "")
                + f". {rules['description']}"
                + (f" Hospital alert: {rules['hospital_alert']}." if rules["hospital_alert"] else "")
            )

    session["messages"].append({"role": "assistant", "content": reply})

    return {
        "session_id":   session_id,
        "reply":        reply,
        "category":     session["category"],
        "turn":         len(session["messages"]) // 2,
        "is_complete":  session["question_index"] >= len(FOLLOWUP_QUESTIONS.get(session["category"] or "", [])),
        "history_count": len(session["messages"]),
    }


@app.get("/ambulance/nearest", tags=["Ambulance"])
def nearest_ambulances(category: EmergencyCategory = EmergencyCategory.UNKNOWN, limit: int = 3):
    """Return nearest available ambulance units for a given emergency category."""
    units = get_nearest_for_category(category.value, limit)
    return {
        "category":      category,
        "required_type": DISPATCH_RULES[category]["ambulance_type"],
        "units":         units,
        "count":         len(units),
    }


@app.post("/dispatch/confirm", tags=["Dispatch"])
def confirm_dispatch(data: DispatchConfirm):
    """
    Confirm a dispatch booking.
    In production: write to PostgreSQL, push to Redis pub/sub, notify driver app.
    """
    unit = next((u for u in MOCK_FLEET if u["unit_id"] == data.unit_id), None)
    if not unit:
        raise HTTPException(status_code=404, detail=f"Unit {data.unit_id} not found or unavailable.")

    booking_id = f"BKG-{uuid.uuid4().hex[:8].upper()}"
    return {
        "booking_id":         booking_id,
        "triage_id":          data.triage_id,
        "unit_id":            data.unit_id,
        "paramedic":          unit["paramedic"],
        "eta_minutes":        unit["eta_minutes"],
        "pickup":             {"lat": data.pickup_lat, "lng": data.pickup_lng},
        "destination":        data.destination_hospital,
        "payment_method":     data.payment_method,
        "status":             "dispatched",
        "dispatched_at":      datetime.utcnow().isoformat() + "Z",
        "estimated_arrival":  f"{unit['eta_minutes']} minutes",
        "hospital_notified":  True,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
import uvicorn
if __name__ == "__main__":
    uvicorn.run("first:app", host="0.0.0.0", port=8000, reload=True)