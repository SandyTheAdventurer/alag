"""Writes made-up training runs for the docs' demo and screenshot.

Usage: python scripts/demo_logs.py LOGDIR
"""

import math
import random
import sys

from alag import ALAG

STEPS = 3000
QUESTIONS = [(a, b) for a in (12, 47, 85, 239, 506) for b in (9, 38, 77, 164)]


def run(root, name, lr, seed, tags=(), note=None, diverge_at=None):
    rng = random.Random(seed)
    config = {"model": "resnet18", "dataset": "cifar10", "lr": lr, "batch_size": 128, "seed": seed}
    try:
        with ALAG("cifar-resnet", name, config=config, root=root, tags=list(tags), note=note, total_steps=STEPS) as logger:
            speed = min(lr / 3e-4, 4)
            floor = 0.12 + 0.05 * abs(math.log10(lr / 1e-3)) + rng.uniform(0, 0.02)
            for step in range(0, STEPS + 1, 10):
                progress = 1 - math.exp(-step * speed / 900)
                loss = floor + (2.3 - floor) * (1 - progress)
                if diverge_at and step >= diverge_at:
                    loss = float("nan") if step >= diverge_at + 100 else loss * math.exp((step - diverge_at) / 20)
                values = {
                    "train/loss": loss * (1 + rng.gauss(0, 0.06)),
                    "train/lr": lr * 0.5 * (1 + math.cos(math.pi * step / STEPS)),
                    "train/tokens": step * 128 * 256,   # never goes down, so it can be the X axis
                }
                if step % 250 == 0:
                    values["val/loss"] = loss * 1.15 + rng.gauss(0, 0.02)
                    values["val/acc"] = min(0.97, 0.1 + 0.85 * progress) - floor / 3 + rng.gauss(0, 0.005)
                logger.log(values, step=step)
                if step % 250 == 0:   # weights settle and drift as training goes on
                    spread = 0.04 + 0.3 * (1 - progress) * min(lr / 1e-3, 3)
                    weights = [rng.gauss(0.02 * progress, spread) for _ in range(400)]
                    logger.log_histogram("weights/fc", weights, step=step)
                    print(f"step {step:>5}  val/loss {values['val/loss']:.3f}  val/acc {values['val/acc']:.3f}")
                if step == 300:
                    logger.event("warmup done")
                if step == 1500:
                    logger.event("unfreeze backbone", layers=4)
                if step == 2000:
                    logger.event("start of decay")
                if step and step % 1000 == 0:
                    logger.checkpoint(f"checkpoints/{name}-{step}.pt", val_acc=round(values.get("val/acc", 0), 3))
                if step % 1000 == 0:
                    skill = 0.55 + 0.4 * progress
                    for a, b in QUESTIONS:
                        expected = expected_answer(a, b)
                        output = worked(a, b, skill, rng)
                        logger.log_sample("addition", f"{a} + {b}", output, expected=expected)
                if diverge_at and step >= diverge_at + 150:
                    raise FloatingPointError("loss is NaN, stopping")
            logger.flag("val/loss", below=0.5, by_step=2000)
            logger.section("training", "train/loss", "train/lr")
            logger.section("validation", "val/loss", "val/acc")
            logger.pin("val/acc")
            logger.overlay("loss: train vs val", "train/loss", "val/loss")
            logger.hide("train/tokens")
    except FloatingPointError:
        pass


def worked(a, b, skill, rng):
    lines, carry = [], 0
    digits_a, digits_b = str(a)[::-1], str(b)[::-1]
    out = []
    for i in range(max(len(digits_a), len(digits_b))):
        x = int(digits_a[i]) if i < len(digits_a) else 0
        y = int(digits_b[i]) if i < len(digits_b) else 0
        s = x + y + carry
        if rng.random() > skill:
            s += 1
        lines.append(f"{x} + {y} + {carry} = {s}, write {s % 10}, carry {s // 10}")
        out.append(str(s % 10))
        carry = s // 10
    if carry:
        out.append(str(carry))
    lines.append("answer " + "".join(reversed(out)))
    return "\n".join(lines)


def expected_answer(a, b):
    return worked(a, b, 2.0, random.Random(0))


def main():
    root = sys.argv[1]
    for seed in (1, 2, 3):
        run(root, f"lr-3e-4-seed{seed}", 3e-4, seed, tags=["baseline"])
        run(root, f"lr-1e-3-seed{seed}", 1e-3, seed + 10,
            note="Higher learning rate: faster early on, similar final accuracy")
    run(root, "lr-1e-2-seed1", 1e-2, 99, tags=["diverged"], note="Too high: blows up after warmup", diverge_at=900)


if __name__ == "__main__":
    main()
