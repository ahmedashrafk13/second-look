"""Run the larger model over the calibration and test receipts and store every reply.

    python -m secondlook.api_model --model gpt-4.1-mini --shots 8

Reads OPENAI_API_KEY and OPENAI_BASE_URL. Any OpenAI-compatible endpoint works.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from secondlook.data import Example, load
from secondlook.schema import parse, prompt
from secondlook.scoring import f1, score


def messages(example: Example, shots: list[Example]) -> list[Any]:
    out: list[Any] = []
    for shot in shots:
        out.append({"role": "user", "content": prompt(shot.text)})
        out.append({"role": "assistant", "content": shot.target.dump()})
    return [*out, {"role": "user", "content": prompt(example.text)}]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--shots", type=int, default=8)
    args = parser.parse_args()
    data = load()
    # The first n, not hand-picked: a chosen set would make the baseline depend on who chose it.
    shots = data["train"][: args.shots]
    client = AsyncOpenAI(max_retries=8)
    slots = asyncio.Semaphore(6)

    async def one(split: str, example: Example) -> dict[str, Any]:
        async with slots:
            started = time.perf_counter()
            reply = await client.chat.completions.create(
                model=args.model,
                messages=messages(example, shots),
                temperature=0,
                max_completion_tokens=2000,
                response_format={"type": "json_object"},
            )
            seconds = time.perf_counter() - started
        assert reply.usage is not None
        return {
            "id": example.id,
            "split": split,
            "reply": reply.choices[0].message.content or "",
            "input_tokens": reply.usage.prompt_tokens,
            "output_tokens": reply.usage.completion_tokens,
            "seconds": round(seconds, 3),
        }

    path = Path("results") / f"{args.model}-{args.shots}shot.jsonl"
    path.parent.mkdir(exist_ok=True)
    rows = [json.loads(r) for r in path.read_text("utf-8").splitlines()] if path.exists() else []
    done = {r["id"] for r in rows}
    jobs = [one(s, e) for s in ("calibration", "test") for e in data[s] if e.id not in done]
    # Saved one by one, so an interrupted run resumes instead of paying twice.
    with path.open("a", encoding="utf-8", newline="\n") as out:
        for job in asyncio.as_completed(jobs):
            rows.append(await job)
            out.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            out.flush()
    targets = {e.id: e.target for split in data.values() for e in split}
    test = [score(parse(r["reply"]), targets[r["id"]]) for r in rows if r["split"] == "test"]
    print(
        f"{path}: F1 {f1(test):.3f}, exact {sum(s.exact for s in test) / len(test):.3f}, "
        f"tokens {sum(r['input_tokens'] for r in rows)} in "
        f"{sum(r['output_tokens'] for r in rows)} out"
    )


if __name__ == "__main__":
    asyncio.run(main())
