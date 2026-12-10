"""Request/response models: the API's public contract."""
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000,
                          examples=["How many sick leaves do I get per year?"])

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        """Strip whitespace and reject questions that are only spaces."""
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class ChatResponse(BaseModel):
    answer: str
    model: str
    latency_ms: int