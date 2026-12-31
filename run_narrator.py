# Narrator pipeline runner, works on a generated draft book or iteratively
from engine.triadic_narrator import (
    TriadicNarrator,
    TriadicIterativeNarrator,
    TriadicPromptNarrator,
    TriadicParagraphNarrator,
    TriadicNarratorParams
)
from engine.triadic_writer import TriadicWriter
from engine.triadic_llm import TriadicLLM

from dmlg import WriterParams, FULL_SYSTEM_FOLDER

# Parameters
MODELS = ["prediction"]
MODEL_PREFIXES = ["base"]
PREFIXES = ["run5"]
CAS_VECTORS = [None]
MAX_CHAPTERS = 1000
MAX_RETRIES = 10
PARAGRAPH = True
PROMPT = False
ITERATIVE = True
DRAFT = False
LEMMA_BLACKLIST = {}
SUFFIX = "_paragraph_book" if PARAGRAPH else \
         "_prompt_book" if PROMPT else \
         "_iter_book" if ITERATIVE else "_book"

WORLD_PROMPT = (
"This is a modern fable about advanced biological prediction technology. "
"Alice and Dorothy are the two main female characters and should be used consistently. "
"Other characters can be used only where they cleanly fit within the storyline. "
"Avoid all nonsensical things and keep the realism very high. "
)

# Main
llm: TriadicLLM = TriadicLLM()

for index in range(len(PREFIXES)):
    model = MODELS[index]
    model_prefix = MODEL_PREFIXES[index]        
    prefix = PREFIXES[index]
    cas_vector = CAS_VECTORS[index] # put to None if no CAS
    dataset_folder = FULL_SYSTEM_FOLDER + model
    print(f"Processing book with prefix {prefix} and CAS {cas_vector}...")

    if PROMPT or PARAGRAPH or ITERATIVE:
        writer: TriadicWriter = TriadicWriter(model, model_prefix)

    params: TriadicNarratorParams = TriadicNarratorParams(
        input_filename=f"{dataset_folder}/output/{prefix}_output.txt",
        output_filename=f"{dataset_folder}/narrator/{prefix}{SUFFIX}.txt",
        world_prompt=WORLD_PROMPT,
        max_chapters=MAX_CHAPTERS,
        max_retries=MAX_RETRIES,
        draft=DRAFT)
    
    writer_params: WriterParams = WriterParams(
        max_chapters = MAX_CHAPTERS,
        lemma_blacklist = LEMMA_BLACKLIST,
        cas_vector = cas_vector
    )

    # Create the desired narrator variant
    if PARAGRAPH:
        narrator: TriadicParagraphNarrator = TriadicParagraphNarrator(
            llm, writer, params, writer_params)
    elif PROMPT:
        narrator: TriadicPromptNarrator = TriadicPromptNarrator(
            llm, writer, params, writer_params)
    elif ITERATIVE:                
        narrator: TriadicIterativeNarrator = TriadicIterativeNarrator(
            llm, writer, params, writer_params)
    else:
        narrator: TriadicNarrator = TriadicNarrator(llm, params)
    
    narrator.process_book()
