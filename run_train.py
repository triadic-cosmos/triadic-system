# Train a model
from engine.triadic_trainer import TriadicTrainer

import time

MODEL = "mix"
PREFIX = "base"
TRAIN = True
OPTIMIZE = False

DATASET = {
"gutenberg": [
    "aesop", "alice", "dorian", "dorothy", "frankenstein",
    "honeymoon", "hyde", "mars", "meta", "time"],
"cosmos": ["alice", "forest", "hyde", "mega", "mix", "oz", "planet"]
}

# Training a dataset model with epoch variants
start = time.perf_counter()

trainer: TriadicTrainer = TriadicTrainer()

if OPTIMIZE:
    trainer.optimize(MODEL, PREFIX, DATASET)
elif TRAIN:
    trainer.train(MODEL, PREFIX, DATASET)
else:
    trainer.evaluate(MODEL, PREFIX, DATASET, True)

print(f"\nTraining time : {time.perf_counter() - start:.1f} s")
