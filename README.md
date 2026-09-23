# 🚑 RapidAid EMS — AI Triage & Dispatch API

> AI-powered pre-hospital emergency triage and ambulance dispatch system built with **FastAPI** and **scikit-learn**.  
> Designed for the Indian healthcare ecosystem with ABHA/ABDM integration, multilingual support, and HL7 FHIR interoperability.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Endpoints](#api-endpoints)
- [AI Triage Model](#ai-triage-model)
- [Ambulance Types](#ambulance-types)
- [Emergency Categories](#emergency-categories)
- [App Prototype](#app-prototype)
- [Roadmap](#roadmap)
- [License](#license)

---

## Overview

RapidAid EMS is a full-stack emergency medical services platform that uses a **Bayesian (Naive Bayes) NLP classifier** to triage patient symptoms in real time, match the right ambulance unit (ALS / BLS / PT), and coordinate pre-hospital care with the receiving hospital — all via a REST API.

The system is built to serve urban and semi-urban areas in Maharashtra, India, with support for Pimpri-Chinchwad and surrounding regions.

---

## Features

| Feature | Description |
|---|---|
| 🤖 AI Triage | Bayesian NLP classifier trained on emergency symptom descriptions |
| 💬 Conversational Triage | Multi-turn chat assistant that refines dispatch category with follow-up questions |
| 🚑 Smart Dispatch | Auto-selects ALS / BLS / PT unit based on emergency severity |
| 📡 IoT Telemetry | Live vitals (HR, SpO2, BP) streamed from ambulance to hospital |
| 🏥 ABHA / ABDM | Patient health record retrieval via Ayushman Bharat Health Account ID |
| 🗣️ Bhashini Ready | Architecture supports multilingual voice input (22+ Indian languages) |
| 🔗 HL7 FHIR | Interoperable data exchange with hospitals via UHI network |
| 💳 Cashless Payment | GPay, PhonePe, card integration support |
| 📍 GPS Tracking | Real-time ambulance location with ETA |

---

## Project Structure

```
rapidaid-ems/
│
├── ai_triage_api.py          # Main FastAPI application + ML model
├── ambulance_app_prototype.html  # Interactive UI prototype (open in browser)
├── README.md                 # This file
│
├── requirements.txt          # Python dependencies
└── .gitignore
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rapidaid-ems.git
cd rapidaid-ems
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install fastapi uvicorn scikit-learn numpy pydantic
```

### 3. Run the API server

```bash
uvicorn ai_triage_api:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open interactive docs

Visit **[http://localhost:8000/docs](http://localhost:8000/docs)** for the full Swagger UI.  
Visit **[http://localhost:8000/redoc](http://localhost:8000/redoc)** for ReDoc documentation.

### 5. View the app prototype

Open `ambulance_app_prototype.html` directly in any browser — no server needed.

---

## API Endpoints

### Triage

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/triage/categories` | List all emergency categories with dispatch rules |
| `POST` | `/triage/assess` | Classify symptoms and get dispatch recommendation |
| `POST` | `/triage/chat` | Multi-turn conversational triage (session-based) |

### Ambulance

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/ambulance/nearest` | Get nearest available units for a category |

### Dispatch

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/dispatch/confirm` | Confirm dispatch booking and assign unit |

---

### Example — Assess symptoms

**Request**
```bash
curl -X POST http://localhost:8000/triage/assess \
  -H "Content-Type: application/json" \
  -d '{
    "symptoms": "chest pain radiating to left arm, sweating, shortness of breath",
    "patient_age": 58,
    "is_conscious": true,
    "location_lat": 18.628,
    "location_lng": 73.798,
    "abha_id": "ABHA-1234-5678"
  }'
```

**Response**
```json
{
  "triage_id": "TRG-A3F2B1C4",
  "predicted_category": "cardiac",
  "confidence": 0.87,
  "confidence_label": "high",
  "dispatch": {
    "priority": "critical",
    "ambulance_type": "ALS",
    "equipment": ["ECG monitor", "defibrillator", "ACLS drugs", "oxygen"],
    "hospital_alert": "Cath lab standby"
  },
  "nearest_units": [
    { "unit_id": "ALS-07", "eta_minutes": 4, "paramedic": "Rajan Patil", "rating": 4.9 }
  ],
  "followup_questions": [
    "Is the patient conscious and breathing?",
    "Is the chest pain radiating to the left arm or jaw?"
  ]
}
```

---

### Example — Conversational triage

**Start a session**
```bash
curl -X POST http://localhost:8000/triage/chat \
  -H "Content-Type: application/json" \
  -d '{ "session_id": "sess_001", "message": "patient has severe chest pain and is sweating" }'
```

**Continue the conversation**
```bash
curl -X POST http://localhost:8000/triage/chat \
  -H "Content-Type: application/json" \
  -d '{ "session_id": "sess_001", "message": "yes, pain is radiating to left arm" }'
```

---

## AI Triage Model

The triage engine uses a **scikit-learn pipeline**:

```
Raw symptom text
      ↓
TF-IDF Vectorizer  (unigrams + bigrams, min_df=1)
      ↓
Multinomial Naive Bayes  (alpha=0.5)
      ↓
Predicted category + confidence score
```

The model is trained at startup on a curated set of emergency symptom phrases across **8 categories**. Confidence thresholds:

| Confidence | Label | Action |
|---|---|---|
| > 0.70 | High | Auto-dispatch |
| 0.45 – 0.70 | Medium | Dispatch + follow-up questions |
| < 0.45 | Low | Flag for human dispatcher review |

> **Production upgrade path:** Replace the Naive Bayes model with a fine-tuned **IndicBERT** or **MuRIL** transformer for Hindi/Marathi multilingual support via the Bhashini API.

---

## Ambulance Types

| Type | Full Name | Use Case |
|---|---|---|
| `ALS` | Advanced Life Support | Cardiac, stroke, trauma, maternity, pediatric |
| `BLS` | Basic Life Support | Seizure, respiratory, moderate emergencies |
| `PT` | Patient Transport | Non-emergency scheduled transfers |

---

## Emergency Categories

| Category | Priority | Ambulance | Hospital Alert |
|---|---|---|---|
| Cardiac | Critical | ALS | Cath lab standby |
| Stroke | Critical | ALS | CT scan + stroke team |
| Trauma | Critical | ALS | Trauma bay standby |
| Maternity | High | ALS | OB/GYN on standby |
| Seizure | High | BLS | Neurology alert |
| Pediatric | High | ALS | Pediatric team alert |
| Respiratory | High | BLS | Respiratory team alert |
| Transport | Low | PT | — |

---

## App Prototype

An interactive **HTML prototype** of the mobile app is included at `ambulance_app_prototype.html`.

Open it in any browser — no build step or server required.

**Screens included:**
- 🏠 **Home** — SOS button, emergency type selector, nearby ambulance list
- 🤖 **AI Triage** — Conversational triage chat with AI assessment card
- 📋 **Booking** — Map preview, fare estimate, cashless payment options
- 📍 **Tracking** — Live GPS map, progress steps, paramedic card, live IoT vitals

---

## Roadmap

- [ ] PostgreSQL database integration with SQLAlchemy
- [ ] Redis pub/sub for real-time driver app notifications
- [ ] IndicBERT/MuRIL multilingual NLP model
- [ ] Bhashini voice-to-text integration
- [ ] ABHA API integration for live patient records
- [ ] WebSocket endpoint for live GPS and telemetry streaming
- [ ] Firebase push notifications for drivers and patients
- [ ] Admin dashboard for fleet and dispatch management
- [ ] Docker + docker-compose setup
- [ ] CI/CD pipeline with GitHub Actions

---

## Requirements

```
fastapi
uvicorn
scikit-learn
numpy
pydantic
```

Save as `requirements.txt` and run `pip install -r requirements.txt`.

---

## License

MIT License — feel free to use, modify, and distribute.

---

> Built for RapidAid EMS · Pimpri-Chinchwad, Maharashtra, India 🇮🇳
