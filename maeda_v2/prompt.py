"""Initial messages of a run. Provisional until the prompts are frozen (2.6 (c)).

The step limit is not mentioned (proposal 19.1.5).
"""
from __future__ import annotations

import json

NO_GLOSSARY = "No sales glossary is provided for this data set."

SYSTEM = """You are a data analyst. Answer the question from the data files and documents of this task.

- In your first reply, restate the question in one or two sentences in the message text, together with your first tool call.
- Work step by step and check your result before calling final_answer.
- When you are done, call final_answer. Put only the answer itself in `answer`, following the answer guidelines.
- Each tool result begins with its step number. List in `supporting_steps` the steps the answer rests on, and for each number in the answer add a claim with the value, the step whose output shows it and where in that output."""

# Only for a run whose answers are checked: without the checks it would be untrue (2.7 #80).
CHECKED = """
- Your answer is checked against this run: each step you cite must have run without an error, each claimed value must appear in that step's output and must not be a number you typed into the code yourself, and each document you cite must have been retrieved or read. Numbers in `answer` should be numbers a tool output showed. If the answer is not accepted you are told why and, if steps remain, you may submit again once."""


def system(checked: bool) -> str:
    return SYSTEM + CHECKED if checked else SYSTEM


def inline_documents(documents: list[dict], inline_limit_chars: int) -> list[dict]:
    """The documents whose whole text is part of the first message."""
    return [d for d in documents if len(d["text"]) <= inline_limit_chars]


def build(*, question: str, guidelines: str, data_files: list[dict], primary: str | None,
          documents: list[dict], inline_limit_chars: int, glossary: str | None,
          checked: bool = False) -> list[dict]:
    """`data_files`: {name, profile} or {name, bytes}. `documents`: {resource_id, name, text}.

    The question and the per-run resource ids come last, so that the part shared
    by the questions of a data set stays a common prefix.
    """
    parts = ["Data files (read-only, under /data):"]
    for item in data_files:
        detail = (json.dumps(item["profile"], ensure_ascii=False, sort_keys=True)
                  if "profile" in item else f"{item['bytes']} bytes")
        parts.append(f"- {item['name']}: {detail}")
    if primary:
        parts.append(f"Data version v0 is the primary table, {primary}.")
    inline = inline_documents(documents, inline_limit_chars)
    for document in inline:
        parts.append(f"<document name=\"{document['name']}\">\n{document['text']}\n</document>")
    parts.append(f"Sales glossary:\n{glossary}" if glossary else NO_GLOSSARY)
    if documents:
        parts.append("Documents:")
        for d in documents:
            how = ("shown in full above" if d in inline
                   else f"{len(d['text'])} characters; read it with read_document")
            parts.append(f"- {d['resource_id']}: {d['name']} ({how})")
    parts.append(f"Question: {question}")
    if guidelines:
        parts.append(f"Answer guidelines: {guidelines}")
    return [{"role": "system", "content": system(checked)},
            {"role": "user", "content": "\n\n".join(parts)}]
