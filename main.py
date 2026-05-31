from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from models.schemas import MeetingInput, MeetingOutput
from agents.transcription_agent import transcription_agent
from agents.summarization_agent import summarization_agent
from agents.action_extractor import action_extractor_agent
from agents.task_prioritizer import task_prioritizer_agent

app = FastAPI(
    title="AI Meeting Notes → Action Tracker",
    description="Converts meeting notes/audio → extracts decisions → tracks action items",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "Meeting Action Tracker API is running!"}


@app.post("/upload-meeting", response_model=MeetingOutput)
async def upload_meeting(data: MeetingInput):
    """
    Step 1: Accept raw meeting notes or audio transcript.
    Runs all 4 agents in sequence and returns structured output.
    """
    try:
        # Agent 1: Clean/transcribe the text
        clean_text = transcription_agent(data.notes)

        # Agent 2: Summarize the meeting
        summary = summarization_agent(clean_text)

        # Agent 3: Extract action items
        actions = action_extractor_agent(clean_text)

        # Agent 4: Prioritize tasks
        prioritized = task_prioritizer_agent(actions)

        return MeetingOutput(
            summary=summary,
            actions=prioritized
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extract-actions")
async def extract_actions(data: MeetingInput):
    """
    Step 2: Only extract and prioritize action items (no summary).
    """
    try:
        clean_text = transcription_agent(data.notes)
        actions = action_extractor_agent(clean_text)
        prioritized = task_prioritizer_agent(actions)
        return {"actions": prioritized}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/get-summary")
async def get_summary(data: MeetingInput):
    """
    Step 3: Only get the meeting summary.
    """
    try:
        clean_text = transcription_agent(data.notes)
        summary = summarization_agent(clean_text)
        return {"summary": summary}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
