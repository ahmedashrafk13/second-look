"""Run the 0.5B model over the calibration and test receipts, keeping token probabilities.

python -m secondlook.local_model --adapter runs/lora-600
"""

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

from secondlook.data import load
from secondlook.schema import parse, prompt
from secondlook.scoring import f1, score
from secondlook.train import BASE


class KeepLogprobs(LogitsProcessor):  # type: ignore[misc]
    """Keeps one number per token. Greedy decoding picks the likeliest token, so that number is
    the maximum. Asking generate() for its logits instead would hold 5 MB per step."""

    def __init__(self) -> None:
        self.steps: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        self.steps.append(scores.float().log_softmax(-1).max(-1).values)
        return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda()
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    data = load()
    todo = [(s, e) for s in ("calibration", "test") for e in data[s][: args.limit]]
    todo.sort(key=lambda pair: len(pair[1].text))

    rows = []
    started = time.perf_counter()
    for i in range(0, len(todo), args.batch):
        part = todo[i : i + args.batch]
        chats = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt(e.text)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for _, e in part
        ]
        inputs = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = inputs.to("cuda")
        keep = KeepLogprobs()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=900,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                logits_processor=LogitsProcessorList([keep]),
                pad_token_id=tokenizer.pad_token_id,
            )
        new = out[:, inputs["input_ids"].shape[1] :]
        chosen = torch.stack(keep.steps, dim=1).cpu()
        for row, ((split, example), ids) in enumerate(zip(part, new.cpu(), strict=True)):
            stop = (ids == tokenizer.eos_token_id).nonzero()
            length = int(stop[0]) + 1 if len(stop) else len(ids)
            logprobs = chosen[row, :length]
            rows.append(
                {
                    "id": example.id,
                    "split": split,
                    "reply": tokenizer.decode(ids[:length], skip_special_tokens=True),
                    "input_tokens": int(inputs["attention_mask"][row].sum()),
                    "output_tokens": length,
                    "min_logprob": round(float(logprobs.min()), 4),
                    "mean_logprob": round(float(logprobs.mean()), 5),
                }
            )
        print(f"{len(rows)}/{len(todo)} {time.perf_counter() - started:.0f}s", flush=True)
    seconds = time.perf_counter() - started
    name = args.adapter.name if args.adapter else "base"
    rows.sort(key=lambda r: r["id"])
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (Path("results") / f"local-{name}.jsonl").write_text(text, "utf-8", newline="\n")
    speed = {
        "receipts": len(rows),
        "seconds": round(seconds, 1),
        "receipts_per_second": round(len(rows) / seconds, 2),
        "batch": args.batch,
        "gpu": torch.cuda.get_device_name(),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20),
    }
    path = Path("results") / f"speed-{name}.json"
    path.write_text(json.dumps(speed, indent=2) + "\n", "utf-8", newline="\n")
    targets = {e.id: e.target for split in data.values() for e in split}
    test = [score(parse(r["reply"]), targets[r["id"]]) for r in rows if r["split"] == "test"]
    print(f"{name}: F1 {f1(test):.3f}, exact {sum(s.exact for s in test) / len(test):.3f}", speed)


if __name__ == "__main__":
    main()
