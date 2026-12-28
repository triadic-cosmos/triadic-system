# Combine multiple existing models into one model
from engine.triadic_trainer import TriadicTrainer

MODEL = "ensemble"
PREFIX = "base"
MODELS = [ "alice", "gutenberg", "hyde", "mega", "mix", "oz", "planet" ]

# Main
trainer: TriadicTrainer = TriadicTrainer()

trainer.combine(MODEL, PREFIX, MODELS)
