import os
import csv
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

FIELDS = ["equipment", "urgency", "hospital", "next_action"]


def load_prompt(version):
    with open(f"prompts/prompt_{version}.txt", "r", encoding="utf-8") as file:
        return file.read()


def predict(complaint_text, system_prompt):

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
            return Complaint.model_validate_json(result)

        except (ValidationError, json.JSONDecodeError):

            if attempt == 0:
                messages.append({
                    "role": "assistant",
                    "content": result
                })

                messages.append({
                    "role": "user",
                    "content": "Return valid JSON matching the required schema."
                })

    return None


def normalize(value):
    return str(value).strip().lower()


def evaluate():

    with open("test_samples.csv", "r", encoding="utf-8") as file:
        samples = list(csv.DictReader(file))

    results = []

    for version in ["v1", "v2"]:

        print(f"\nEvaluating Prompt {version}...")
        system_prompt = load_prompt(version)

        for index, sample in enumerate(samples, start=1):

            print(f"Testing sample {index}/{len(samples)}")

            prediction = predict(sample["complaint"], system_prompt)

            row = {
                "prompt_version": version,
                "sample_id": index,
                "complaint": sample["complaint"],
            }

            correct_fields = 0

            if prediction:

                predicted_data = prediction.model_dump()

                for field in FIELDS:

                    expected = sample[field]
                    predicted = predicted_data[field]

                    is_correct = normalize(expected) == normalize(predicted)

                    row[f"{field}_expected"] = expected
                    row[f"{field}_predicted"] = predicted
                    row[f"{field}_correct"] = is_correct

                    if is_correct:
                        correct_fields += 1

            else:

                for field in FIELDS:
                    row[f"{field}_expected"] = sample[field]
                    row[f"{field}_predicted"] = "VALIDATION_FAILED"
                    row[f"{field}_correct"] = False

            row["sample_accuracy"] = correct_fields / len(FIELDS)

            results.append(row)

    # Save detailed results
    output_file = "accuracy.csv"

    column_names = [
        "prompt_version",
        "sample_id",
        "complaint",
        "equipment_expected",
        "equipment_predicted",
        "equipment_correct",
        "urgency_expected",
        "urgency_predicted",
        "urgency_correct",
        "hospital_expected",
        "hospital_predicted",
        "hospital_correct",
        "next_action_expected",
        "next_action_predicted",
        "next_action_correct",
        "sample_accuracy"
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(results)

    # Calculate aggregate accuracy
    print("\n" + "=" * 50)
    print("           EVALUATION RESULTS")
    print("=" * 50)

    for version in ["v1", "v2"]:

        version_results = [
            row for row in results
            if row["prompt_version"] == version
        ]

        total_checks = len(version_results) * len(FIELDS)
        correct_checks = sum(
            row[f"{field}_correct"]
            for row in version_results
            for field in FIELDS
        )

        overall_accuracy = correct_checks / total_checks

        print(f"\nPrompt {version.upper()}")
        print(f"Overall accuracy: {overall_accuracy * 100:.2f}%")

        for field in FIELDS:

            correct = sum(
                row[f"{field}_correct"]
                for row in version_results
            )

            accuracy = correct / len(version_results)

            print(f"{field.capitalize()} accuracy: {accuracy * 100:.2f}%")

    print(f"\nDetailed results saved to {output_file}")


if __name__ == "__main__":
    evaluate()