"""LoRA fine-tune of Qwen2.5-0.5B-Instruct on a 4 GB GPU.

python -m secondlook.train --examples 600 --out runs/lora-600
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from secondlook.data import SEED, Example, load
from secondlook.schema import prompt

BASE = os.environ.get("SECONDLOOK_BASE", "Qwen/Qwen2.5-0.5B-Instruct")

LOSS_SLICE = 128


def encode(tokenizer, example: Example) -> tuple[list[int], list[int]]:  # type: ignore[no-untyped-def]
    """Token ids, and labels in which the prompt is masked: only the JSON is learned."""
    chat = [{"role": "user", "content": prompt(example.text)}]
    question = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    head = tokenizer(question, add_special_tokens=False)["input_ids"]
    tail = tokenizer(example.target.dump() + tokenizer.eos_token, add_special_tokens=False)
    return head + tail["input_ids"], [-100] * len(head) + tail["input_ids"]


def batches(
    encoded: list[tuple[list[int], list[int]]], size: int, rng: random.Random
) -> list[list[tuple[list[int], list[int]]]]:
    """Similar lengths together, so little of the 4 GB goes to padding. Batch order is random."""
    order = sorted(encoded, key=lambda e: len(e[0]) + rng.random() * 40)
    out = [order[i : i + size] for i in range(0, len(order), size)]
    rng.shuffle(out)
    return out


def collate(batch: list[tuple[list[int], list[int]]], pad: int) -> dict[str, torch.Tensor]:
    width = max(len(ids) for ids, _ in batch)
    return {
        "input_ids": torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in batch]).cuda(),
        "attention_mask": torch.tensor(
            [[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch]
        ).cuda(),
        "labels": torch.tensor([lab + [-100] * (width - len(lab)) for _, lab in batch]).cuda(),
    }


def answer_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Cross-entropy over the JSON tokens only.

    The usual path builds scores over 151,936 tokens for every prompt position and then masks
    them out. On a 4 GB card that is the difference between fitting and not.
    """
    qwen = model.get_base_model()
    hidden = qwen.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state
    labels = batch["labels"][:, 1:]
    learned = labels != -100
    states, wanted = hidden[:, :-1][learned], labels[learned]

    def part(state: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        logits = qwen.lm_head(state).float()
        return torch.nn.functional.cross_entropy(logits, label, reduction="sum")

    # Scores for one slice at a time, recomputed on the way back, so a long receipt needs no
    # more memory than a short one.
    slices = zip(states.split(LOSS_SLICE), wanted.split(LOSS_SLICE), strict=True)
    total = sum(checkpoint(part, a, b, use_reentrant=False) for a, b in slices)
    return total / len(wanted)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steps", type=int, help="stop early, for a smoke test")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    # Fail instead of letting Windows page GPU memory to system RAM, which is 10x slower.
    torch.cuda.set_per_process_memory_fraction(0.88)
    rng = random.Random(args.seed)

    data = load()
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    train = [encode(tokenizer, e) for e in data["train"][: args.examples]]
    held_out = [encode(tokenizer, e) for e in data["calibration"]]
    if args.steps:
        held_out = held_out[:8]
    # Full precision on purpose. A GTX 1650 multiplies 16-bit matrices three times slower than
    # 32-bit ones (14.1 ms against 4.5 ms for one MLP projection), so halving the size of the
    # weights would triple the training time.
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable({"use_reentrant": False})
    model.enable_input_require_grads()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules=targets,
            task_type="CAUSAL_LM",
        ),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    per_epoch = math.ceil(math.ceil(len(train) / args.batch) / args.accumulate)
    total = per_epoch * args.epochs
    warmup = max(1, total // 20)

    def rate(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, rate)

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def loss_on(sample: list[tuple[list[int], list[int]]]) -> float:
        model.eval()
        losses = []
        for i in range(0, len(sample), args.batch):
            part = collate(sample[i : i + args.batch], tokenizer.pad_token_id)
            losses.append(float(answer_loss(model, part)))
        model.train()
        return sum(losses) / len(losses)

    history = [{"step": 0, "calibration_loss": round(loss_on(held_out), 4)}]
    print(history[-1], flush=True)
    started, step = time.time(), 0
    for epoch in range(args.epochs):
        running: list[float] = []
        plan = batches(train, args.batch, rng)
        for index, batch in enumerate(plan, start=1):
            loss = answer_loss(model, collate(batch, tokenizer.pad_token_id))
            running.append(float(loss))
            (loss / args.accumulate).backward()
            if index % args.accumulate and index != len(plan):
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == args.steps:
                print(
                    f"step {step}/{total} loss {sum(running) / len(running):.4f} "
                    f"{time.time() - started:.0f}s",
                    flush=True,
                )
            if step == args.steps:
                break
        history.append(
            {
                "step": step,
                "train_loss": round(sum(running) / len(running), 4),
                "calibration_loss": round(loss_on(held_out), 4),
            }
        )
        print(f"epoch {epoch + 1}", history[-1], flush=True)
        if step == args.steps:
            break
    model.save_pretrained(args.out)
    record = {
        "base": "Qwen/Qwen2.5-0.5B-Instruct",
        "examples": len(train),
        "epochs": args.epochs,
        "rank": args.rank,
        "lr": args.lr,
        "seed": args.seed,
        "effective_batch": args.batch * args.accumulate,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "gpu": torch.cuda.get_device_name(),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "minutes": round((time.time() - started) / 60, 1),
        "history": history,
    }
    results = Path("results") / f"train-{args.out.name}.json"
    results.write_text(json.dumps(record, indent=2) + "\n", "utf-8", newline="\n")


if __name__ == "__main__":
    main()
