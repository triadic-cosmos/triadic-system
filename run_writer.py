# Generate books with model
from engine.triadic_writer import TriadicWriter
from dmlg import WriterParams

import time

MODEL = "hyde-mistral"
PREFIX = "base"
MAX_LINES = 3000
MAX_CHAPTERS = 50
LEMMA_BLACKLIST = {"mr", "mrs", "dr"}
PROMPT = []
CAS_VECTOR = [1] * 0
MATRIX = False

# Generation main using keywords, prompt and beam search
start = time.perf_counter()

print("Generating books...")

writer: TriadicWriter = TriadicWriter(MODEL, PREFIX)
params: WriterParams = WriterParams(
    max_lines = MAX_LINES,
    max_chapters = MAX_CHAPTERS,
    prompt = PROMPT,
    lemma_blacklist = LEMMA_BLACKLIST,
    cas_vector = CAS_VECTOR,
    matrix = MATRIX
)
writer.write(params)

print(f"Generation time : {time.perf_counter() - start:.1f} s")
