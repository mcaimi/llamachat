"""Print the OpenAPI schema (used to generate the frontend API types).

Models sent as JSON inside multipart form fields are not referenced by any
route signature, so they are added to the components explicitly.
"""

import json

from pydantic.json_schema import models_json_schema

from app.main import app
from app.schemas import IngestOptions, TurnSettings

EXTRA_MODELS = [TurnSettings, IngestOptions]


def build_schema() -> dict:
    schema = app.openapi()
    _, extra = models_json_schema(
        [(m, "validation") for m in EXTRA_MODELS],
        ref_template="#/components/schemas/{model}",
    )
    schema.setdefault("components", {}).setdefault("schemas", {}).update(extra.get("$defs", {}))
    return schema


if __name__ == "__main__":
    print(json.dumps(build_schema(), indent=2))
