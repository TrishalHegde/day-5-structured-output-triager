import os
import json

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from triager import Complaint

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "openai/gpt-oss-20b"


def load_prompt(version):
    prompt_path = f"prompts/prompt_{version}.txt"

    with open(prompt_path, "r", encoding="utf-8") as file:
        return file.read()


def triage_complaint(complaint_text, system_prompt):

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": complaint_text}
    ]

    for attempt in range(2):

        result = ""

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                response_format={"type": "json_object"}
            )

            result = response.choices[0].message.content

            validated_complaint = Complaint.model_validate_json(result)

            return validated_complaint

        except (ValidationError, json.JSONDecodeError) as e:

            print(f"\nValidation failed on attempt {attempt + 1}: {e}")

            if attempt == 0:
                messages.append({
                    "role": "assistant",
                    "content": result
                })

                messages.append({
                    "role": "user",
                    "content": (
                        "Your previous response failed validation. "
                        "Return a valid JSON object matching the schema exactly."
                    )
                })

            else:
                print("Retry failed. Could not validate the response.")
                return None


# Select prompt version
print("=" * 50)
print("       HOSPITAL EQUIPMENT COMPLAINT TRIAGER")
print("=" * 50)

print("\nSelect prompt version:")
print("1. Prompt v1 (Basic)")
print("2. Prompt v2 (Few-shot examples)")

choice = input("\nEnter your choice (1/2): ").strip()

if choice not in ["1", "2"]:
    print("Invalid choice. Exiting.")
    exit()

PROMPT_VERSION = f"v{choice}"
SYSTEM_PROMPT = load_prompt(PROMPT_VERSION)

print(f"\nUsing Prompt {PROMPT_VERSION}")
print("Enter a complaint below.")
print("Type 'exit' to quit.\n")


# CLI loop
while True:

    complaint_text = input("Complaint: ").strip()

    if complaint_text.lower() in ["exit", "quit"]:
        print("Triager closed.")
        break

    if not complaint_text:
        continue

    try:

        result = triage_complaint(complaint_text, SYSTEM_PROMPT)

        if result:
            print("\n--- Structured Complaint ---")
            print(result.model_dump_json(indent=2))
            print("---------------------------\n")

    except Exception as e:
        print(f"\nAPI or processing error: {e}\n")