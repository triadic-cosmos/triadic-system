# Narrator pipeline runner, works on a generated draft book or iteratively
from engine.triadic_narrator import (
    TriadicNarrator,
    TriadicIterativeNarrator,
    TriadicPromptNarrator,
    TriadicParagraphNarrator,
    TriadicTransformNarrator,
    TriadicNarratorParams
)
from engine.triadic_writer import TriadicWriter
from engine.triadic_llm import TriadicLLM

from dmlg import WriterParams, DATA_FOLDER

# Parameters
MODELS = ["oz"]
MODEL_PREFIXES = ["base"]
PREFIXES = ["run4"]
CAS_VECTORS = [[2.0, 0.0, 0.0, 0.0]]
MAX_CHAPTERS = 1000
MAX_RETRIES = 10
PARAGRAPH = True
DRAFT = False
PROMPT = False
TRANSFORM = False
ITERATIVE = True
MATRIX = False
LEMMA_BLACKLIST = {}
SUFFIX = "_transform_book" if TRANSFORM else "_iter_book" if PROMPT or ITERATIVE else "_book"

WORLD_PROMPT = (
"The main hero character is Dorothy. "
"The main villain character is the Wizard. "
"Try to limit the amount of characters in the narrative. "
)

# Main
llm: TriadicLLM = TriadicLLM()

for index in range(len(PREFIXES)):
    model = MODELS[index]
    model_prefix = MODEL_PREFIXES[index]        
    prefix = PREFIXES[index]
    cas_vector = CAS_VECTORS[index] # put to None if no CAS
    dataset_folder = DATA_FOLDER + model
    print(f"Processing book with prefix {prefix} and CAS {cas_vector}...")

    if not TRANSFORM and (PROMPT or ITERATIVE or PARAGRAPH):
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
        cas_vector = cas_vector,
        matrix = MATRIX        
    )

    # Create the desired narrator
    if PARAGRAPH:
        narrator: TriadicParagraphNarrator = TriadicParagraphNarrator(
            llm, writer, params, writer_params)
    elif TRANSFORM:
        narrator: TriadicTransformNarrator = TriadicTransformNarrator(
            llm, model, params, writer_params)
    elif PROMPT:
        narrator: TriadicPromptNarrator = TriadicPromptNarrator(
            llm, writer, params, writer_params)
    elif ITERATIVE:                
        narrator: TriadicIterativeNarrator = TriadicIterativeNarrator(
            llm, writer, params, writer_params)
    else:
        narrator: TriadicNarrator = TriadicNarrator(llm, params)
    
    narrator.process_book()
