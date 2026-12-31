# Output book evaluator runner
from engine.triadic_llm import TriadicLLM
from engine.triadic_evaluator import TriadicEvaluator

from dmlg import FULL_SYSTEM_FOLDER

import time

DATASET_NAME = "prediction"
BOOK_PREFIX = "mlp3"
DATASET_FOLDER = FULL_SYSTEM_FOLDER + DATASET_NAME + "/"
BOOK_FILENAME = DATASET_FOLDER + "output/" + BOOK_PREFIX + "_output.txt"
EVALUATION_FILENAME = DATASET_FOLDER + "evaluation/" + BOOK_PREFIX + "_evaluation.txt"

# Main
llm: TriadicLLM = TriadicLLM()
evaluator: TriadicEvaluator = TriadicEvaluator(llm)

start = time.perf_counter()
evaluator.evaluate_book(BOOK_FILENAME, EVALUATION_FILENAME)
print(f"Evaluation time : {time.perf_counter() - start:.1f} s")
