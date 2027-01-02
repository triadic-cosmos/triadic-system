# Train a model
from engine.triadic_trainer import TriadicTrainer
from dmlg import DATA_FOLDER

from os import listdir
from os.path import isfile

import time

MODEL = "trollope"
PREFIX = "base"
TRAIN = True
OPTIMIZE = False

DATASET = {"cosmos": [ "trollope" ]}

def create_dataset(name: str) -> dict:
    files = [f.replace(".txt", "") for f in listdir(f"{DATA_FOLDER}datasets/{name}/book")] 
    return { name: files }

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
