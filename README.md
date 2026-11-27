# Hospital Equipment Complaint Triager

An AI-powered structured complaint triaging system that extracts key information from hospital equipment complaints using an LLM, Pydantic validation, and prompt engineering.

## Features

- Structured complaint extraction
- Urgency classification (Low, Medium, High, Critical)
- Hospital and equipment identification
- Recommended next action generation
- Pydantic-based output validation
- Retry mechanism for invalid outputs
- Prompt Version 1 (Basic)
- Prompt Version 2 (Few-shot prompting)
- Automated evaluation using test samples
- CSV-based accuracy reporting

## Tech Stack

- Python
- Groq API
- OpenAI-compatible API client
- Pydantic
- uv
- CSV

## Project Structure

```text
day-5-structured-output-triager/
├── prompts/
│   ├── prompt_v1.txt
│   └── prompt_v2.txt
├── src/
│   └── day_5_structured_output_triager/
│       ├── triager.py
│       ├── main.py
│       └── evaluate.py
├── test_samples.csv
├── accuracy.csv
├── .env
├── .gitignore
├── pyproject.toml
└── README.md
```

## Setup

Install dependencies:

```bash
uv add openai pydantic python-dotenv
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key
```

## Run the Triager

```bash
uv run python src/day_5_structured_output_triager/main.py
```

Select Prompt V1 or V2 and enter a complaint.

## Run Evaluation

```bash
uv run python src/day_5_structured_output_triager/evaluate.py
```

The evaluation compares both prompt versions against the test dataset and generates `accuracy.csv`.

## Evaluation Results

| Metric | Prompt V1 | Prompt V2 |
|---|---:|---:|
| Overall Accuracy | 66.25% | 68.75% |
| Equipment | 90% | 95% |
| Urgency | 75% | 60% |
| Hospital | 100% | 100% |
| Next Action | 0% | 20% |

## Observations

- Few-shot prompting improved overall accuracy from 66.25% to 68.75%.
- Equipment extraction improved from 90% to 95%.
- Hospital identification achieved 100% accuracy in both prompt versions.
- Urgency classification performed better with Prompt V1.
- Next-action generation remains the biggest area for improvement.

## Key Learnings

- Structured outputs using Pydantic.
- Prompt engineering and few-shot prompting.
- LLM API integration using Groq.
- JSON output enforcement.
- Validation and retry mechanisms.
- Evaluating LLM performance using datasets.
- Comparing prompt versions quantitatively.

## Disclaimer

This project is a learning prototype. AI-generated complaint classifications and recommendations are not intended to replace clinical, biomedical engineering, or hospital safety personnel.
