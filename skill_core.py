"""Core logic: synonym normalisation, skill verification, and Groq calls."""
import json
import re
import time
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_MODEL = "openai/gpt-oss-120b"

# Canonical skill name -> aliases that may appear in a description.
# Aliases of length <= 2 are matched case-sensitively to avoid false matches.
SYNONYMS = {
    "JavaScript": ["JS", "javascript", "ecmascript"],
    "TypeScript": ["TS", "typescript"],
    "Python": ["python", "python3"],
    "Java": ["java"],
    "Go": ["Go", "golang"],
    "R": ["R"],
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Machine Learning": ["ML", "machine learning"],
    "Deep Learning": ["DL", "deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "Artificial Intelligence": ["AI", "artificial intelligence"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "Large Language Models": ["llm", "llms", "large language model"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch", "torch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Statistics": ["statistics", "statistical analysis", "stats"],
    "Data Visualization": ["data visualization", "data visualisation", "dataviz"],
    "Excel": ["excel", "ms excel", "microsoft excel"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "React": ["react", "reactjs", "react.js"],
    "Redux": ["redux"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "Spring Boot": ["spring boot", "springboot"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "REST APIs": ["rest api", "restful api", "restful", "rest"],
    "Microservices": ["microservices", "microservice"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Terraform": ["terraform"],
    "Jenkins": ["jenkins"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration"],
    "Linux": ["linux"],
    "Git": ["git", "github"],
    "JIRA": ["jira"],
    "Agile": ["agile", "scrum"],
    "Requirements Gathering": ["requirements gathering", "requirement gathering"],
    "MLOps": ["mlops"],
    "Communication": ["communication", "communicate"],
    "Teamwork": ["teamwork", "team player", "collaboration"],
    "Problem Solving": ["problem solving", "problem-solving"],
    "Leadership": ["leadership"],
    "Time Management": ["time management"],
    "Attention to Detail": ["attention to detail", "detail-oriented"],
    "Stakeholder Management": ["stakeholder management"],
    "Critical Thinking": ["critical thinking"],
}

ALIAS_TO_CANON = {}
for _canon, _aliases in SYNONYMS.items():
    ALIAS_TO_CANON[_canon.lower()] = _canon
    for _alias in _aliases:
        ALIAS_TO_CANON[_alias.lower()] = _canon


class ExtractionError(Exception):
    """Raised when the LLM call fails or returns unusable output."""


def normalise(raw: str) -> str:
    """Map a raw skill to its canonical name; keep unknown skills as written."""
    cleaned = re.sub(r"\s+", " ", str(raw)).strip(" .,;:-\u2022*")
    return ALIAS_TO_CANON.get(cleaned.lower(), cleaned)


def _term_in_text(term: str, text: str) -> bool:
    parts = [re.escape(part) for part in term.split()]
    body = r"[\s\-]+".join(parts)
    if len(term) <= 2:
        pattern = r"(?<![A-Za-z0-9+#])" + body + r"(?![A-Za-z0-9+#])"
        return re.search(pattern, text) is not None
    pattern = r"(?<![A-Za-z0-9+#])" + body + r"(?:s|es)?(?![A-Za-z0-9+#])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def verify_skill(skill: str, description: str) -> bool:
    """A skill or one of its listed synonyms must appear in the description."""
    terms = SYNONYMS.get(skill, []) + [skill]
    return any(_term_in_text(term, description) for term in terms)


def clean_and_verify(raw_skills, description):
    """Normalise, de-duplicate, and drop skills not verified in the description."""
    kept, dropped, seen = [], [], set()
    for raw in raw_skills:
        skill = normalise(raw)
        if not skill or skill.lower() in seen:
            continue
        seen.add(skill.lower())
        (kept if verify_skill(skill, description) else dropped).append(skill)
    return kept, dropped


def load_prompt(name: str) -> str:
    prompt_path = PROMPT_DIR / f"{name}.txt"
    if not prompt_path.exists():
        raise ExtractionError(
            f"Prompt file not found: {prompt_path.name}. "
            "Check that the prompts folder was uploaded to GitHub."
        )
    return prompt_path.read_text(encoding="utf-8")


def parse_skill_json(text: str):
    """Parse model output into a list of strings."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
        if not match:
            raise ExtractionError(
                f"Model did not return JSON. Response preview: {text[:300]!r}"
            )
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as e:
            raise ExtractionError(f"Invalid JSON from model: {e}")

    if isinstance(data, dict):
        data = data.get("skills")

    if not isinstance(data, list) or not all(
        isinstance(skill, str) for skill in data
    ):
        raise ExtractionError(
            "JSON must contain a list of skill strings, for example "
            '{"skills": ["Python", "SQL"]}.'
        )

    return data


def _chat(client, model, prompt, max_tokens, json_mode):
    """Send a Groq chat request with parameters compatible with GPT-OSS."""
    kwargs = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_completion_tokens": max_tokens,
    }

    # GPT-OSS requires a reasoning format when JSON mode is enabled.
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_format"] = "hidden"

    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(3):
        try:
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if not content:
                raise ExtractionError(
                    "Groq returned an empty response. Try again or use another model."
                )
            return content
        except ExtractionError:
            raise
        except Exception as e:
            name = type(e).__name__
            if attempt < 2 and name in (
                "RateLimitError",
                "APIConnectionError",
                "APITimeoutError",
            ):
                time.sleep(2 * (attempt + 1))
                continue
            message = str(e)
            raise ExtractionError(
                f"Groq API error ({name}): {message[:700]}"
            ) from e


def extract_skills(
    client,
    description,
    model=DEFAULT_MODEL,
    prompt_name="extract_skills_v1",
):
    """Call Groq for one job description and return (kept, dropped, raw count)."""
    description = (description or "").strip()
    if not description:
        return [], [], 0

    prompt = load_prompt(prompt_name).replace("{description}", description)
    raw = parse_skill_json(_chat(client, model, prompt, 700, True))
    kept, dropped = clean_and_verify(raw, description)
    return kept, dropped, len(raw)


def write_summary(client, role, table_text, n_postings, model=DEFAULT_MODEL):
    """Generate a short natural-language summary of skill demand for one role."""
    prompt = (
        load_prompt("summary")
        .replace("{role}", role)
        .replace("{n_postings}", str(n_postings))
        .replace("{table}", table_text)
    )
    return _chat(client, model, prompt, 500, False).strip()
