import json
import re
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from pprint import pprint

import requests

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
OPENWEBUI_URL = "https://chat.csde.caci.com/api/chat/completions"
API_KEY = "sk-XXXX"
MODEL = "anthropic.claude-3-7-sonnet-20250219-v1:0"
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

# ID of knowledge workspace where LUNAR specification documents are uploaded
KNOWLEDGE_ID = "409886e3-8c62-477b-9b11-636cf3fe5409"

SCHEMA_PATH = Path("lunar.data.schema.json")
OUTPUT_PATH = Path("lunar.synthetic.dataset.json")

# load previously generated dataset for validation purposes
LOAD_EXISTING_DATASET = True

SYSTEM = """
You are generating synthetic data grounded in the provided LUNAR documents.
All numerical values, names, and identifiers must match or derive directly from those documents.
Do not fabricate new models or values unless necessary for relational completeness.
Respond only with output in the format of a JSON string.
Annotate the string with ```json<json-content>```
"""


# -------------------------------------------------------------
# Utility Functions
# -------------------------------------------------------------
def call_openwebui(prompt: str, knowledge_id: str | None = None, temperature=0.1):
    """Helper to call Open WebUI chat endpoint"""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }
    if knowledge_id:
        payload["files"] = [{"type": "collection", "id": knowledge_id}]
    else:
        print("Warning! No knowledge ID provided")
    resp = requests.post(OPENWEBUI_URL, headers=HEADERS, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]

def extract_json(text: str):
    """Extract valid JSON from model output"""
    code_blocks = re.findall(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, flags=re.DOTALL)
    candidate = code_blocks[0] if code_blocks else re.search(r"\{.*\}|\[.*\]", text, flags=re.DOTALL).group(0)
    candidate = re.sub(r",\s*}", "}", candidate)
    candidate = re.sub(r",\s*\]", "]", candidate)
    return json.loads(candidate)

def validate_type(value, expected_type):
    """Check if a Python value matches the declared schema type."""
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "float":
        return isinstance(value, (float, int))
    if expected_type == "int":
        return isinstance(value, int)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "date":
        if not isinstance(value, str):
            return False
        try:
            datetime.fromisoformat(value)
            return True
        except ValueError:
            return False
    return True

def parse_constraint(constraint):
    """Extract numeric ranges or enumerations from constraint strings."""
    numeric = re.findall(r"between\s+([\d.]+)\s+and\s+([\d.]+)", constraint)
    enum = re.findall(r"one of:\s*(.+)", constraint)
    unique = "unique identifier" in constraint.lower()
    return {
        "range": tuple(map(float, numeric[0])) if numeric else None,
        "enum": [x.strip() for x in enum[0].split(",")] if enum else None,
        "unique": unique,
    }


# -------------------------------------------------------------
# STEP 1 — Load schema
# -------------------------------------------------------------
schema = json.loads(SCHEMA_PATH.read_text())
entities = {e["name"]: e for e in schema["entities"]}
print(f"Loaded {len(entities)} tables from schema: {list(entities.keys())}\n")


# ---------------------------------------------------------------------
# STEP 2 — Build table dependency graph
# ---------------------------------------------------------------------
dependencies = defaultdict(list)
dependents = defaultdict(list)

for e in schema["entities"]:
    table = e["name"]
    for rel in e.get("relationships", []):
        if rel["type"].startswith("many"):
            dependencies[table].append(rel["to"])
            dependents[rel["to"]].append(table)

# Topological ordering
def topo_sort(entities, deps):
    ordered, visited = [], set()
    def visit(node):
        if node in visited:
            return
        for d in deps.get(node, []):
            visit(d)
        visited.add(node)
        ordered.append(node)
    for n in entities:
        visit(n)
    return ordered

table_order = topo_sort(entities, dependencies)
print("Table generation order:")
print(" → ".join(table_order), "\n")


# ---------------------------------------------------------------------
# STEP 3 — Generate tables in order, enforcing FKs
# ---------------------------------------------------------------------
id_registry = {}
synthetic_data = {}
skipped_tables = []

if LOAD_EXISTING_DATASET:
    with open(OUTPUT_PATH, 'r') as f:
        synthetic_data = json.load(f)
    print(f"Dataset loaded from {OUTPUT_PATH}")

else:
    for table_name in table_order:
        entity = entities[table_name]

        # Build FK guidance text
        fk_guidance_lines = []
        for rel in entity.get("relationships", []):
            if rel["type"].startswith("many"):
                parent = rel["to"]
                fk_field = rel["field"]
                valid_ids = id_registry.get(parent)
                if valid_ids:
                    fk_guidance_lines.append(
                        f'- Field "{fk_field}" must reference an existing record in "{parent}". '
                        f'Choose from: {valid_ids[:50]}'
                    )
        fk_guidance = "\n".join(fk_guidance_lines)

        prompt = f"""
Generate 4-16 records for the table "{table_name}" using the schema below.
If appropriate, generate exactly as many documents as needed based on the document contents.
For example, if it's clear there are 4 options for a table, generate exactly 4.
Use the following foreign-key guidance to ensure referential integrity:
{fk_guidance}

Schema:
{json.dumps(entity, indent=2)}

Rules:
- Follow field types and ranges exactly.
- Use exact numeric values and text based on LUNAR documents when available. If unavailable, generate plausible values based on the constraints.
- When generating IDs, make them intuitively named so that other tables can easily reference them as foreign keys during generation.
- Output ONLY a JSON array of records, no commentary or extra strings.
"""

        print(f"Generating table {table_name}...")
        response = call_openwebui(prompt, knowledge_id=KNOWLEDGE_ID)
        try:
            rows = extract_json(response)
            print(f"Success! Rows for {table_name}:")
            pprint(rows)
            synthetic_data[table_name] = rows
        except Exception as e:
            print(f"Parse error for {table_name}: {e}")
            synthetic_data[table_name] = []
            skipped_tables.append(table_name)

        # Capture IDs for future use as foreign keys
        id_field = next((f["name"] for f in entity["fields"] if f["name"].endswith("_id")), None)
        if id_field:
            ids = [r.get(id_field, str(uuid.uuid4())) for r in rows]
            id_registry[table_name] = ids

        print(f"Generated {len(rows)} rows for {table_name}\n")

    print(f"Table generation finished! Number of skipped tables: {len(skipped_tables)}")


# ---------------------------------------------------------------------
# STEP 4 — Referential Integrity Validation
# ---------------------------------------------------------------------
def validate_links(data, entities):
    issues = []
    for e in entities.values():
        table = e["name"]
        for rel in e.get("relationships", []):
            if rel["type"].startswith("many"):
                fk_field = rel["field"]
                target = rel["to"]

                target_entity = entities.get(target, {})
                pk_field = next(
                    (f["name"] for f in target_entity.get("fields", [])
                     if f["name"].endswith("_id") or
                        "unique identifier" in f.get("constraints", "").lower()),
                    None
                )

                valid_ids = {r.get(pk_field) for r in data.get(target, []) if pk_field}
                for row in data.get(table, []):
                    fk_value = row.get(fk_field)
                    if fk_value not in valid_ids:
                        issues.append((table, fk_field, fk_value))
    return issues

missing_links = validate_links(synthetic_data, entities)
if missing_links:
    print("Referential integrity issues found:")
    pprint(missing_links)
else:
    print("All foreign-key links valid.\n")


# ---------------------------------------------------------------------
# STEP 5 — Field Type & Range Sanity Check
# ---------------------------------------------------------------------
def sanity_check(dataset, entities):
    """Validate types, numeric ranges, enums, and uniqueness."""
    errors = []
    for entity in entities.values():
        table = entity["name"]
        records = dataset.get(table, [])
        if not records:
            continue

        for field in entity["fields"]:
            fname, ftype = field["name"], field["type"]
            constraint = field.get("constraints", "")
            info = parse_constraint(constraint)

            values = [r.get(fname) for r in records if fname in r]

            # Type check
            for v in values:
                if v is None and fname == "end_date":
                    continue
                if not validate_type(v, ftype):
                    errors.append((table, fname, v, f"Type mismatch (expected {ftype})"))

            # Range check
            if info["range"]:
                low, high = info["range"]
                for v in values:
                    if isinstance(v, (int, float)) and not (low <= float(v) <= high):
                        errors.append((table, fname, v, f"Out of range {low}-{high}"))

            # Enum check
            if info["enum"]:
                allowed = [a.strip("[]'\"") for a in info["enum"]]
                for v in values:
                    if isinstance(v, str) and v not in allowed:
                        errors.append((table, fname, v, f"Not in {allowed}"))

            # Uniqueness check
            if info["unique"] and len(set(values)) < len(values):
                errors.append((table, fname, None, "Duplicate unique identifier"))
    return errors

sanity_issues = sanity_check(synthetic_data, entities)
if sanity_issues:
    print("Sanity check found issues:")
    for t, f, v, msg in sanity_issues[:20]:
        print(f"- {t}.{f}: {v} → {msg}")
    print(f"... ({len(sanity_issues)} total issues)\n")
else:
    print("All field types and constraints valid.\n")


# ---------------------------------------------------------------------
# STEP 6 — PostgreSQL Compatibility Check
# ---------------------------------------------------------------------
def check_postgres_compatibility(dataset, entities):
    issues = []
    id_sets = {}  # track primary keys per table

    for entity in entities.values():
        table = entity["name"]
        records = dataset.get(table, [])
        if not records:
            continue

        # Gather field definitions
        fields = entity["fields"]
        pkey_field = next((f["name"] for f in fields if "unique identifier" in f.get("constraints", "").lower()), None)

        # Collect primary keys
        if pkey_field:
            seen = set()
            for r in records:
                pid = r.get(pkey_field)
                if pid in seen:
                    issues.append((table, pkey_field, pid, "Duplicate primary key"))
                else:
                    seen.add(pid)
            id_sets[table] = seen

        for row in records:
            for f in fields:
                fname = f["name"]
                ftype = f["type"]
                val = row.get(fname)

                # Skip nullables
                if val is None:
                    continue

                # Identifier validity
                if not re.match(r"^[a-z0-9_]+$", fname):
                    issues.append((table, fname, val, "Invalid field name for PostgreSQL"))

                # String encoding check
                if isinstance(val, str):
                    try:
                        val.encode("utf-8")
                    except UnicodeEncodeError:
                        issues.append((table, fname, val, "Non-UTF8 text"))

                # Date validation
                if ftype == "date":
                    try:
                        datetime.fromisoformat(val)
                    except Exception:
                        issues.append((table, fname, val, "Invalid ISO date format"))

                # Numeric parse test
                if ftype in ("float", "int"):
                    try:
                        _ = float(val)
                    except Exception:
                        issues.append((table, fname, val, "Non-numeric value in numeric field"))

                # Boolean validation
                if ftype == "boolean" and not isinstance(val, bool):
                    issues.append((table, fname, val, "Invalid boolean literal"))

    return issues

pg_issues = check_postgres_compatibility(synthetic_data, entities)
if pg_issues:
    print("PostgreSQL load simulation found issues:")
    for t, f, v, msg in pg_issues[:20]:
        print(f"- {t}.{f}: {v} → {msg}")
    print(f"... ({len(pg_issues)} total issues)\n")
else:
    print("Dataset is PostgreSQL-safe — ready for import.\n")


# ---------------------------------------------------------------------
# STEP 7 — Save dataset
# ---------------------------------------------------------------------
OUTPUT_PATH.write_text(json.dumps(synthetic_data, indent=2))
print(f"Synthetic dataset saved to {OUTPUT_PATH.resolve()}")
