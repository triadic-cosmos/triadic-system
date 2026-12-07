# Train a model
from engine.triadic_trainer import TriadicTrainer

import time

MODEL = "hyde-mistral"
PREFIX = "base"
TRAIN = True
OPTIMIZE = False
EVALUATE = False
CAS_VECTOR_SIZE = 0

# Training a dataset model with epoch variants
start = time.perf_counter()

trainer: TriadicTrainer = TriadicTrainer()

if OPTIMIZE:
    trainer.optimize(MODEL, PREFIX)
elif TRAIN:
    trainer.train(MODEL, PREFIX, EVALUATE, CAS_VECTOR_SIZE)
else:
    trainer.evaluate(MODEL, PREFIX, True)

print(f"\nTraining time : {time.perf_counter() - start:.1f} s")
