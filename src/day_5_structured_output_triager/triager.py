from pydantic import BaseModel, Field
from typing import Literal


class Complaint(BaseModel):
    equipment: str = Field(description="Name of the equipment involved")
    urgency: Literal["low", "medium", "high", "critical"]
    hospital: str = Field(description="Name of the hospital")
    next_action: str = Field(description="Recommended next action to resolve the complaint")