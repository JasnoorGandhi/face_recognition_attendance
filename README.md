# AttendX — Face Recognition Attendance System

An end-to-end automated attendance system that uses deep learning-based face recognition to detect and identify multiple students from a single group photo. Built with dlib embeddings, FastAPI, and React.

---

## Overview

Traditional attendance — roll calls, sign-in sheets — is slow and easy to game. AttendX replaces this with a single group photo: upload one image of a classroom, and the system automatically detects every face, matches each against enrolled students, and marks attendance in seconds.

The project evolved through two recognition approaches — an initial LBPH baseline for establishing the pipeline, and a final dlib ResNet embedding model for production use.

---

## Key Results

| Metric | Value |
|---|---|
| Recognition accuracy (held-out test) | **96.7%** |
| Training images required per identity | 15 |
| Baseline comparison (LBPH, 100 images/identity) | 91.1% |
| Out-of-distribution test accuracy | **100%** (14/14 identified) |
| False positive rate (OOD test) | 0% |
| Embedding dimensionality | 128 |

The dlib-based model achieves higher accuracy than the LBPH baseline while requiring **6.7x fewer training images per person** — a critical advantage for real-world enrollment where collecting 100 photos per student isn't practical.

---

## How It Works

```
Group Photo Upload
        │
        ▼
Face Detection (dlib HOG detector)
        │
        ▼
Facial Landmark Alignment (68-point predictor)
        │
        ▼
128-dim Embedding Extraction (dlib ResNet)
        │
        ▼
Nearest-Neighbour Matching (euclidean distance)
        │
        ▼
Threshold Check (< 0.6 → recognised, else rejected)
        │
        ▼
Attendance Marked (Present / Absent) in SQLite
```

Each enrolled student is represented by **multiple stored embeddings** (one per enrollment photo, typically 15), not a single averaged vector. A new face only needs to be close to *any* of these stored embeddings to be recognised — making the system more robust to variation in lighting, angle, and expression.

---

## Tech Stack

**Machine Learning / Computer Vision**
- `dlib` — face detection, landmark prediction, embedding extraction
- `OpenCV` — image processing, annotation
- `numpy` — vector operations, distance calculations

**Backend**
- `FastAPI` — REST API framework
- `SQLite` — attendance, student, and user records
- `JWT` (python-jose) + `bcrypt` — authentication and password hashing

**Frontend**
- `React` + `Vite` — admin and student dashboards
- `Recharts` — attendance analytics visualization
- `React Router` — client-side routing

---

## Features

### Admin
- Enroll new students by uploading 10–15 face photos
- Upload a group photo to mark attendance for an entire class in one action
- View full attendance sheet with session/status filters
- Reports dashboard with per-student attendance percentage, below-75% alerts, and CSV export
- Remove or update student records without retraining the model

### Student
- Login to view personal attendance history
- Real-time attendance percentage with progress tracking
- Automatic low-attendance warning (below 75%)

---

## Project Structure

```
attendance_system/
├── backend/
│   ├── main.py                 # FastAPI app entry point
│   ├── database.py             # SQLite schema + connection
│   ├── auth.py                 # JWT + password hashing
│   ├── models.py                # Pydantic schemas
│   ├── ml/
│   │   ├── embeddings.py       # dlib embedding computation
│   │   └── recognition.py      # group photo recognition pipeline
│   ├── routers/
│   │   ├── auth.py
│   │   ├── students.py
│   │   ├── attendance.py
│   │   ├── reports.py
│   │   └── student.py
│   └── storage/
│       ├── embeddings.pkl              # enrolled student embeddings
│       ├── shape_predictor_68_face_landmarks.dat
│       └── dlib_face_recognition_resnet_model_v1.dat
│
└── frontend/
    └── src/
        ├── pages/               # Login, Dashboard, Enroll, Reports, etc.
        ├── components/          # Layout, shared UI
        └── api/                 # FastAPI client functions
```

---

## API Endpoints

```
AUTH
POST   /auth/login
POST   /auth/logout
POST   /auth/change-password

STUDENTS (admin only)
GET    /students
POST   /students/enroll
PUT    /students/{student_id}
DELETE /students/{student_id}

ATTENDANCE (admin only)
POST   /attendance/upload              # core recognition endpoint
GET    /attendance
GET    /attendance/{student_id}
GET    /attendance/session/{session_label}

REPORTS (admin only)
GET    /reports/summary
GET    /reports/student/{student_id}
GET    /reports/export

STUDENT SELF-SERVICE
GET    /student/me
GET    /student/me/attendance
```

Full interactive API documentation available at `/docs` (Swagger UI) once the backend is running.

---

## Getting Started

### Prerequisites
- Python 3.10 or 3.11 (dlib prebuilt wheels are most reliable on these versions)
- Node.js 18+
- cmake (only needed if compiling dlib from source)

### Backend Setup

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt

# Place dlib model files in storage/:
#   shape_predictor_68_face_landmarks.dat
#   dlib_face_recognition_resnet_model_v1.dat
#   embeddings.pkl

uvicorn main:app --reload --port 8000
```

Backend runs at `http://localhost:8000`. Default admin login: `admin` / `admin123`.

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:3000`.

---

## Experimental Methodology

To validate the recognition approach, a leakage-free train/test split was used:

1. Images sorted deterministically, then shuffled with a fixed random seed
2. Test set carved from the front of the shuffled list
3. Training set drawn from the remainder
4. Overlap explicitly verified to be zero at the file level

The model was then evaluated:
- **Standard test** — held-out images from the same dataset (96.7% accuracy)
- **Out-of-distribution test** — completely unseen images sourced externally, including a mix of enrolled and unenrolled individuals (100% accuracy, 0% false positives)

Recognition threshold (0.6 euclidean distance) was empirically tuned using this OOD test — correct matches ranged from 0.29 to 0.52, providing clear separation from the rejection boundary.

---

## Limitations & Future Work

- No liveness detection — a photograph could currently be presented in place of a real face
- dlib's HOG detector performs best on frontal faces; steep angles may reduce detection rate
- Tested primarily on visually distinct individuals (celebrity dataset); a visually homogeneous cohort may show reduced separation between embeddings
- Current deployment is single-instance/local; horizontal scaling would require migrating from SQLite to PostgreSQL and introducing a proper vector index (e.g. FAISS) for large enrollment databases

Planned improvements include liveness detection, ArcFace/FaceNet comparison for larger cohorts, and containerized deployment for institutional use.

---

## License

This project was built as an academic exercise. Model files (dlib pretrained weights) are subject to their original licenses from dlib.net.
