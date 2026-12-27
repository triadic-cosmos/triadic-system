# Train a model
from engine.triadic_trainer import TriadicTrainer

import time

MODEL = "oz"
PREFIX = "base"
TRAIN = True
OPTIMIZE = False

# Training a dataset model with epoch variants
start = time.perf_counter()

trainer: TriadicTrainer = TriadicTrainer()

if OPTIMIZE:
    trainer.optimize(MODEL, PREFIX)
elif TRAIN:
    trainer.train(MODEL, PREFIX)
else:
    trainer.evaluate(MODEL, PREFIX, True)

print(f"\nTraining time : {time.perf_counter() - start:.1f} s")
