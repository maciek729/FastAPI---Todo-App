"""
routers/backpain.py

Back Pain Rule Engine Router
Integrates the back pain evaluation system into the foundation application.
"""
from typing import Annotated, List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette import status
from database import SessionLocal
from .auth import get_current_user
from starlette.responses import RedirectResponse
from fastapi.templating import Jinja2Templates

templates = Jinja2Templates(directory="templates")

router = APIRouter(
    prefix='/backpain',
    tags=['backpain']
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


db_dependency = Annotated[Session, Depends(get_db)]
user_dependency = Annotated[dict, Depends(get_current_user)]


# -----------------------------
# Pydantic Models
# -----------------------------
class MovementScreen(BaseModel):
    aslr_left: Optional[str] = Field(None, description="normal / limited / painful")
    aslr_right: Optional[str] = Field(None, description="normal / limited / painful")
    forward_flexion_provokes_pain: Optional[bool] = False
    extension_provokes_pain: Optional[bool] = False
    extension_relieves: Optional[bool] = False
    flexion_relieves: Optional[bool] = False
    plank_seconds: Optional[int] = None
    gait_asymmetry: Optional[str] = Field(None, description="none / mild / moderate / severe")


class Psychosocial(BaseModel):
    phq2_positive: Optional[bool] = False
    catastrophizing: Optional[bool] = False
    sleep_quality: Optional[str] = Field(None, description="bad/ok/good")


class RedFlags(BaseModel):
    fever: Optional[bool] = False
    unexplained_weight_loss: Optional[bool] = False
    history_of_cancer: Optional[bool] = False
    progressive_neurological_deficit: Optional[bool] = False
    bowel_bladder_dysfunction: Optional[bool] = False
    major_trauma: Optional[bool] = False


class PatientIntake(BaseModel):
    patient_id: Optional[str] = None
    age: Optional[int] = None
    sex: Optional[str] = None
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None
    occupation: Optional[str] = None
    pain_nrs: Optional[int] = Field(None, ge=0, le=10)
    pain_worse_sitting: Optional[bool] = False
    pain_worse_standing: Optional[bool] = False
    pain_duration_days: Optional[int] = None
    red_flags: Optional[RedFlags] = RedFlags()
    movement: Optional[MovementScreen] = MovementScreen()
    psychosocial: Optional[Psychosocial] = Psychosocial()
    prior_pt: Optional[bool] = False
    prior_imaging: Optional[bool] = False
    current_meds: Optional[List[str]] = []


# -----------------------------
# Exercise Library
# -----------------------------
EXERCISE_LIBRARY: Dict[str, Dict[str, Any]] = {
    "diaphragmatic_breathing": {
        "name": "Diaphragmatic breathing (neutral spine)",
        "instructions": "Sit or lie comfortably. Breathe through the nose, feel the lower ribs expand. 5 min, 3x/day.",
        "contraindications": [],
        "progression": "Increase duration, add dual-tasking (arm movement) while keeping neutral spine."
    },
    "supine_dead_bug": {
        "name": "Supine dead-bug (neutral)",
        "instructions": "Lie supine, neutral spine. Alternate arm/leg lowering with control. 3 sets x 8 reps each side.",
        "contraindications": ["unstable spine"],
        "progression": "Increase range, slow tempo, add light ankle weights."
    },
    "prone_press_up": {
        "name": "Prone press-up (extension)",
        "instructions": "Lie prone, press up with hands keeping pelvis on bed. 3x10 holds 2s. Only if extension-tolerant.",
        "contraindications": ["flexion-intolerance"],
        "progression": "Add holds or increase repetitions."
    },
    "sit_to_stand_neutral": {
        "name": "Sit-to-stand (neutral spine)",
        "instructions": "Stand up/sit down keeping neutral spine. 3 sets x 10 reps.",
        "contraindications": [],
        "progression": "Add load or tempo changes."
    },
    "farmer_carry": {
        "name": "Farmer carry (loaded)",
        "instructions": "Carry weight with neutral spine for 30-60s. 3 rounds. Only when pain controlled.",
        "contraindications": ["acute pain", "neurological deficit"],
        "progression": "Increase weight or duration."
    }
}


# -----------------------------
# Rule Engine Logic
# -----------------------------
def has_any_red_flag(rf: RedFlags) -> bool:
    """Check if any red flags are present."""
    return any([
        rf.fever,
        rf.unexplained_weight_loss,
        rf.history_of_cancer,
        rf.progressive_neurological_deficit,
        rf.bowel_bladder_dysfunction,
        rf.major_trauma
    ])


def evaluate_patient_pathway(intake: PatientIntake) -> Dict[str, Any]:
    """
    Main rule engine logic to determine treatment pathway and exercises.
    """
    # Urgent safety check
    if intake.red_flags and has_any_red_flag(intake.red_flags):
        return {
            "action": "urgent_referral",
            "pathway": None,
            "rationale": "One or more red flags present — urgent specialist referral required.",
            "exercises": []
        }

    # Directional preference scoring
    flexion_score = 1 if intake.movement and intake.movement.forward_flexion_provokes_pain else 0
    extension_score = 1 if intake.movement and intake.movement.extension_provokes_pain else 0
    mixed = False
    if flexion_score and extension_score:
        mixed = True

    # ASLR assessment
    aslr_problem = False
    if intake.movement and (intake.movement.aslr_left in ("limited", "painful") or 
                           intake.movement.aslr_right in ("limited", "painful")):
        aslr_problem = True

    plank_secs = intake.movement.plank_seconds or 0 if intake.movement else 0

    # Pathway decision tree
    if mixed or (intake.pain_worse_sitting and intake.pain_worse_standing):
        pathway = "Level 1 - Neutral spine & core stability"
        rationale = "Mixed directional intolerance or pain worse both sitting & standing. Start with neutral spine motor control."
        exercises = [
            EXERCISE_LIBRARY["diaphragmatic_breathing"],
            EXERCISE_LIBRARY["supine_dead_bug"],
            EXERCISE_LIBRARY["sit_to_stand_neutral"]
        ]
    elif flexion_score and not extension_score:
        if intake.movement and intake.movement.extension_relieves:
            pathway = "Level 2 - Controlled extension exposure"
            rationale = "Flexion-provoked pain relieved by extension — graded extension exposure appropriate."
            exercises = [
                EXERCISE_LIBRARY["prone_press_up"],
                EXERCISE_LIBRARY["sit_to_stand_neutral"]
            ]
        else:
            pathway = "Level 1 - Neutral spine & motor control"
            rationale = "Flexion-provoked pain without clear relief from extension — begin with neutral control."
            exercises = [
                EXERCISE_LIBRARY["diaphragmatic_breathing"],
                EXERCISE_LIBRARY["supine_dead_bug"]
            ]
    elif extension_score and not flexion_score:
        if intake.movement and intake.movement.flexion_relieves:
            pathway = "Level 2 - Controlled flexion exposure"
            rationale = "Extension-provoked pain relieved by flexion — graded flexion exposure appropriate."
            exercises = [
                EXERCISE_LIBRARY["sit_to_stand_neutral"],
                EXERCISE_LIBRARY["supine_dead_bug"]
            ]
        else:
            pathway = "Level 1 - Neutral spine & motor control"
            rationale = "Extension-provoked pain without clear relief from flexion — begin with neutral control."
            exercises = [
                EXERCISE_LIBRARY["diaphragmatic_breathing"],
                EXERCISE_LIBRARY["supine_dead_bug"]
            ]
    elif plank_secs >= 40 and not aslr_problem and (intake.pain_nrs is not None and intake.pain_nrs <= 3):
        pathway = "Level 3 - Functional strength & load tolerance"
        rationale = "Good trunk endurance, low pain and minimal asymmetry — progress to functional loading."
        exercises = [
            EXERCISE_LIBRARY["farmer_carry"],
            EXERCISE_LIBRARY["sit_to_stand_neutral"]
        ]
    else:
        pathway = "Level 1 - Neutral spine & motor control"
        rationale = "Default to establishing motor control and neutral spine as baseline."
        exercises = [
            EXERCISE_LIBRARY["diaphragmatic_breathing"],
            EXERCISE_LIBRARY["supine_dead_bug"]
        ]

    # If ASLR problem present, prioritize motor control
    if aslr_problem and "Level 3" not in pathway:
        included = {ex['name'] for ex in exercises}
        if EXERCISE_LIBRARY["supine_dead_bug"]["name"] not in included:
            exercises.insert(0, EXERCISE_LIBRARY["supine_dead_bug"])

    return {
        "action": "recommendation",
        "pathway": pathway,
        "rationale": rationale,
        "exercises": exercises
    }


def redirect_to_login():
    """Redirect to login page and clear cookies."""
    redirect_response = RedirectResponse(url="/auth/login-page", status_code=status.HTTP_302_FOUND)
    redirect_response.delete_cookie(key="access_token")
    return redirect_response


# -----------------------------
# Page Routes
# -----------------------------
@router.get("/assessment-page")
async def render_assessment_page(request: Request):
    """Render the patient assessment form page."""
    try:
        user = await get_current_user(request.cookies.get('access_token'))
        
        if user is None:
            return redirect_to_login()
        
        return templates.TemplateResponse("backpain-assessment.html", {
            "request": request,
            "user": user
        })
    except:
        return redirect_to_login()


@router.get("/results-page")
async def render_results_page(request: Request):
    """Render the evaluation results page."""
    try:
        user = await get_current_user(request.cookies.get('access_token'))
        
        if user is None:
            return redirect_to_login()
        
        return templates.TemplateResponse("backpain-results.html", {
            "request": request,
            "user": user
        })
    except:
        return redirect_to_login()


# -----------------------------
# API Endpoints
# -----------------------------
@router.post("/evaluate", status_code=status.HTTP_200_OK)
async def evaluate_patient(
    user: user_dependency,
    intake: PatientIntake
):
    """
    Evaluate patient intake and return treatment pathway recommendation.
    Requires authentication.
    """
    if user is None:
        raise HTTPException(status_code=401, detail='Authentication Failed')
    
    try:
        result = evaluate_patient_pathway(intake)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/exercises", status_code=status.HTTP_200_OK)
async def get_exercise_library(user: user_dependency):
    """
    Get the complete exercise library.
    Requires authentication.
    """
    if user is None:
        raise HTTPException(status_code=401, detail='Authentication Failed')
    
    return {"exercises": EXERCISE_LIBRARY}


@router.get("/ping", status_code=status.HTTP_200_OK)
async def ping():
    """Health check endpoint for the back pain module."""
    return {"status": "ok", "module": "backpain"}