from openai import OpenAI, Omit
import os, uuid
from pydantic import BaseModel, Field
from typing import Dict, List

client = OpenAI(
    api_key=os.environ["OPENCODE_API_KEY"],
    base_url=os.environ["OPENCODE_BASE_URL"],
    default_headers={
        "User-Agent": "my-ovm-research-agent/1.0",
        "x-opencode-session": str(uuid.uuid4()),
    },
)

MODEL = os.environ["OPENCODE_MODEL"]

class Observation(BaseModel):
    name: str
    description: str

class ObservationResponse(BaseModel):
    observations: List[Observation]

class ChatResponse(BaseModel):
    plan : str
    code: str

def llm_parse_observations(env_output:str) -> ObservationResponse:
    response = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Your role is to parse a given environment output to structured object with "
                    "each observation name and its short description based on the given response schema."
                ),
            },
            {
                "role": "user",
                "content": f"Environment output:\n{env_output}",
            }
        ],
        temperature=0.1,
        response_format=ObservationResponse
    )

    if response.choices[0]:
        out = response.choices[0].message.parsed

        if out is None:
            return None

        return {
            obs.name: obs.description
            for obs in out.observations
        }
    else:
        return None


def call_llm_parse(messages) -> tuple[str, str]:
    response = client.chat.completions.parse(
        model=MODEL,
        messages=messages,
        #max_completion_tokens=1200,
        temperature=None if 'gpt' in MODEL else 1.0,
        response_format=ChatResponse,
        reasoning_effort="high"
    )

    if not response.choices:
        return "", ""

    message = response.choices[0].message

    if message.parsed is None:
        print("Parsing failed:", message.content)
        return "", ""

    out = message.parsed
    return out.plan, out.code


def call_llm(messages):
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        #max_completion_tokens=1200,
        temperature=1.0,
        reasoning_effort="medium"
    )

    if response.choices[0]:
        out = response.choices[0].message.content
        out = out.replace("```python", "").replace("```", "").strip()
        return out
    else:
        return ""