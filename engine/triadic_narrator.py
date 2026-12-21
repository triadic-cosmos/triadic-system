# triadic_narrator.py
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import difflib
import time
import re

from .triadic_writer import TriadicWriter
from .triadic_llm import TriadicLLM

from dmlg import (
    WriterParams,
    WriterStory,
    WriterEnvironment,
    Configuration,
    AgentBuilder,
    TrainingBatchBuilder,
    WriterAgent,
    Curriculum
)

FIX_PROMPT = (
"Fix the following book chapter grammatically and semantically. "
"Make it narratively coherent, a literary masterpiece. " 
"Make sure there is proper and exciting narrative arc. "
"Try to stay close to the original content. "
"Keep all story elements related and realistic. "
"Fill the gaps and fix broken sentences. "
"Use purely descriptive sentences, no conversations. Do not add a title! "
"No explanations or references between parentheses. No formatting symbols. " 
"Avoid any duplication. End the story with a line containing: The End. "
"This is the chapter: "
)

FIX_PARAGRAPH_PROMPT = (
"Use the material provided in the draft paragraph to write a paragraph. "
"Make sure it is a proper follow-up story paragraph for the given previous paragraph! "
"There is no need to repeat material from the previous paragraph. "
"Ensure that the transition from previous to the new paragraph is smooth and logical. "
"Strongly avoid any big or abrupt changes in characters or locations! "
"Make it narratively coherent, a literary masterpiece. "
"Do not repeat anything from the supplied previous paragraph. "
"Use purely descriptive sentences, no conversations. Do not add a title! "
"$WORLD No explanations or references between parentheses. No formatting symbols. "
"Avoid duplication. End the paragraph with a line containing: The End. "
"This is the previous paragraph: "
"$PREVIOUS This is the draft paragraph: "
)

SUMMARY_PROMPT = (
"Transform the following draft book chapter into a detailed writing prompt. "
"Preserve all important plot points, character interactions, themes, "
"discoveries, conflicts and emotional developments. "
"The resulting prompt must contain sufficient information to allow "
"a new chapter to be written without access to the original draft. "
"Do not summarize for a reader. "
"Create a specification for an author. "
"Avoid parentheses or other formatting symbols. "
"This are some general world guidelines. $WORLD "
"End the prompt with a line containing: The End. "
"This is the chapter title: '$TITLE'. "
"This is the chapter: "
)

WRITE_PROMPT = (
"Transform the following prompt into a very high quality book chapter. "
"Make it a literary masterpiece. "
"Avoid parentheses or other formatting symbols. "
"Do not add a chapter title! "
"End the chapter with a line containing: The End. "
"This is the prompt: "
)

CHECK_PROMPT = (
"Check if the second chapter is a natural continuation of the first chapter. "
"Assume these should be two consecutive chapters in a real book. "
"Evaluate three dimensions internally: "
"1) Structural continuity (causality, time, objects, motivations), "
"2) Emotional continuity (tone, character consistency), "
"3) Thematic continuity (themes, atmosphere, narrative direction). "
"Combine these into a single score between 1 and 100, with 100 a perfect continuation. "
"Do not explain the score. Write the result as: Score: <number> and stop after that. "
"The first chapter has title '$TITLE1' and text: $SEQ1\n"
"The second chapter has title '$TITLE2' and text: $SEQ2"
)

DRAFT_CHECK_PROMPT = (
"Check if the second paragraph is a natural continuation of the first paragraph. "
"Assume these should be two consecutive paragraphs in a real fiction book. "
"The book should be interesting and readable with publishable quality. "
"Evaluate three dimensions internally: "
"1) Structural continuity (causality, time, objects, motivations), "
"2) Emotional continuity (tone, character consistency), "
"3) Thematic continuity (themes, atmosphere, narrative direction). "
"Combine these into a single score between 1 and 100, with 100 a perfect continuation. "
"Do not explain the score. Write the result as: Score: <number> and stop after that. "
"The first paragraph has as text: $SEQ1\n"
"The second paragraph has as text: $SEQ2"
)

BRIDGE_PROMPT = (
"Write a short transition of around 5 lines from the first chapter to the second chapter. "
"Keep it subtle and do not summarize or repeat either chapter. "
"Align the emotional, thematic and structural direction of the second chapter with the first chapter. "
"Do not introduce new events, characters or objects that are not implied by the chapters. "
"Avoid repetition, avoid recursive phrasing, avoid looping structures. "
"Start the transition with 'The Begin.' and end it with 'The End.' as markers. "
"Stop generation after writing the transition.\n"
"The first chapter has title '$TITLE1' and text: $SEQ1\n"
"The second chapter has title '$TITLE2' and text: $SEQ2"
)

# Narrator book chapter
@dataclass
class TriadicNarratorChapter:
    original_sentences: List[str]

# Narrator configuration
@dataclass(frozen=True)
class TriadicNarratorParams:
    input_filename: str
    output_filename: str
    write_mode: str = "w"
    world_prompt: str = ""
    max_chapters: int = 1000
    min_chapter_sentences: int = 15
    min_prompt_sentences: int = 10
    min_transition_sentences: int = 2
    max_transition_sentences: int = 15
    min_paragraphs: int = 5
    min_paragraph_sentences: int = 5
    max_paragraph_sentences: int = 30
    paragraph_sliding_window: int = 50
    max_chapter_lines: int = 100
    min_score: int = 85
    min_draft_score: int = 70
    min_transition_score: int = 90
    evaluations: int = 2
    max_retries: int = 10
    max_lines: int = 40
    max_tokens: int = 5000
    draft: bool = False

# Narrator
@dataclass
class TriadicNarrator:
    llm: TriadicLLM
    params: TriadicNarratorParams
    start_chapter: TriadicNarratorChapter = None

    def read_chapters(self) -> List[TriadicNarratorChapter]:
        with open(self.params.input_filename, "r", encoding="utf-8-sig") as input_file:
            lines = input_file.read().splitlines()
            lines.append("END CHAPTER")
        
            sentences = []
            chapters = []
            
            for line in lines:
                if line.startswith("="):
                    continue
                
                if "CHAPTER" in line:
                    if len(sentences) > 1:
                        sentences.pop(0)
                        sentences.pop(-1)
                        chapter = TriadicNarratorChapter(sentences.copy())
                        chapters.append(chapter)
                    sentences.clear()
                    continue
                
                sentences.append(line)
                    
            print(f"chapters = {len(chapters)}")
            return chapters
    
    def process_book(self):
        with open(self.params.output_filename, self.params.write_mode, encoding='utf-8-sig') as output_file:             
            start = time.perf_counter()

            print("Processing book")
            chapters = self.read_chapters()[:self.params.max_chapters]
            previous_chapter = self.start_chapter
            index = 0
            
            while index < len(chapters):
                chapter_nr = index + 1
                print(f"Processing chapter {chapter_nr}")
                chapter = chapters[index]
                 
                # Moderate chapter
                moderation_success = False
                chapter.moderated_sentences = chapter.original_sentences
                for t in range(self.params.max_retries):
                    moderated = self.llm.moderate(FIX_PROMPT, f"CHAPTER-{chapter_nr}",
                        chapter.original_sentences, self.params.max_tokens)
                    if len(moderated) >= self.params.min_chapter_sentences:
                        chapter.moderated_sentences = moderated
                        moderation_success = True
                        break
                                 
                # Determine a title for chapter
                for t in range(self.params.max_retries):
                    title = self.llm.generate_title(chapter.moderated_sentences, self.params.max_tokens)
                    title = title.replace('"', "")
                    chapter.title = title
                    if title != "Untitled":
                        break
                if chapter.title == "Untitled" and moderation_success:
                    continue # full retry of chapter when the moderation succeeded
                                                  
                # Determine a score for moderated chapter
                for t in range(self.params.max_retries):
                    score = self.llm.score(chapter.moderated_sentences, chapter.title, self.params.max_tokens)
                    chapter.moderated_score = score
                    if score > 0:
                        break
                if chapter.moderated_score < self.params.min_score and moderation_success:
                    continue # full retry of chapter when the moderation succeeded

                # Determine transition to previous chapter without retries
                transition = []
                if previous_chapter:                       
                    transition = bridge_chapters(self.llm, previous_chapter, chapter, self.params.max_tokens)
                    if len(transition) >= self.params.min_transition_sentences and \
                       len(transition) <= self.params.max_transition_sentences and \
                       transition[-1] != chapter.moderated_sentences[-1] and \
                        check_no_repetition(transition):
                        output_file.write("% TRANSITION\n")
                        for line in transition:
                            output_file.write(line + "\n")
                        output_file.write("\n")
                    previous_chapter.transition = transition
                previous_chapter = chapter
        
                # Write chapter to output file
                output_file.write(f"% {'-' * 50}\n")
                if moderation_success:
                    output_file.write("% CHAPTER")
                else:
                    output_file.write("% ORIGINAL CHAPTER")                
                output_file.write(f" {chapter_nr} : SCORE = {chapter.moderated_score}\n")
                output_file.write(f"% {'-' * 50}\n")
                output_file.write(f"\chapter{{{chapter.title}}}\n\n")
                for line in chapter.moderated_sentences:
                    output_file.write(line + "\n")
                output_file.write("\n")
                output_file.flush()
                
                # Go to next chapter
                index += 1 
                
            output_file.write(f"% Elapsed time : {time.perf_counter() - start:.1f} s\n\n")

# Iterative Narrator
@dataclass
class TriadicIterativeNarrator:
    llm: TriadicLLM
    writer: TriadicWriter
    params: TriadicNarratorParams
    writer_params: WriterParams
    start_chapter: TriadicNarratorChapter = None
    
    def process_book(self):
        print("Processing iterative book")

        with open(self.params.output_filename, self.params.write_mode, encoding='utf-8-sig') as output_file:             
            start = time.perf_counter()

            ctx = self.writer.agent.new_context()
            if self.writer_params.cas_vector:
                ctx.set_cas_vector(self.writer_params.cas_vector)
            
            chapter_nr = 1
            previous_chapter = self.start_chapter
            
            while chapter_nr <= self.params.max_chapters:
                print(f"Generating chapter {chapter_nr}")
                
                # Generate chapter
                copy_ctx = ctx.copy()
                story: WriterStory = self.writer.agent.write_chapter(copy_ctx, self.writer_params)
                chapter = TriadicNarratorChapter(story.to_natural())
                print(f"Generated chapter has {len(chapter.original_sentences)} lines")                

                # Moderate chapter
                moderation_success = False
                for _ in range(self.params.max_retries):
                    moderated = self.llm.moderate(FIX_PROMPT, f"CHAPTER-{chapter_nr}",
                        chapter.original_sentences, self.params.max_tokens)
                    if len(moderated) >= self.params.min_chapter_sentences:
                        chapter.moderated_sentences = moderated
                        moderation_success = True
                        break                    
                if not moderation_success:
                    continue
                print(f"Moderated chapter has {len(chapter.moderated_sentences)} lines")                

                # Determine chapter title
                title_success = False
                for _ in range(self.params.max_retries):
                    title = self.llm.generate_title(chapter.moderated_sentences, self.params.max_tokens)
                    title = title.replace('"', "")
                    chapter.title = title
                    if title != "Untitled":
                        title_success = True
                        break
                if not title_success:
                    continue
                print(f"The chapter title is {chapter.title}")

                # Determine a score for moderated chapter
                chapter.moderated_score = 0
                for _ in range(self.params.max_retries):
                    score = self.llm.score(chapter.moderated_sentences, chapter.title, self.params.max_tokens)
                    chapter.moderated_score = score
                    if score > 0:
                        break
                if chapter.moderated_score < self.params.min_score:
                    continue
                print(f"The chapter has score {chapter.moderated_score}")

                # Determine a transition to previous chapter
                chapter.transition = None
                if previous_chapter:
                    old_moderated_sentences = previous_chapter.moderated_sentences.copy()
                    for _ in range(self.params.max_retries):
                        transition = bridge_chapters(self.llm, previous_chapter, chapter, self.params.max_tokens)
                        if len(transition) >= self.params.min_transition_sentences and \
                           len(transition) <= self.params.max_transition_sentences and \
                           transition[-1] != chapter.moderated_sentences[-1] and \
                            check_no_repetition(transition):
                            # indicate transition by double empty line
                            chapter.transition = transition
                            previous_chapter.moderated_sentences.extend(transition)
                            print(f"The previous chapter has a transition of {len(transition)} lines")
                            break

                # Determine if the new chapter is a good transition from previous chapter
                chapter.transition_score = 100
                if previous_chapter:
                    check_prompt = bridge_prompt(CHECK_PROMPT, previous_chapter, chapter)
                    for _ in range(self.params.max_retries):
                        score = self.llm.score_prompt(check_prompt, self.params.max_tokens)
                        chapter.transition_score = score
                        if score > 0:
                            break
                    if chapter.transition_score < self.params.min_transition_score:
                        # remove transition from previous chapter
                        previous_chapter.moderated_sentences = old_moderated_sentences
                        continue
                    print(f"The chapter has transition score {chapter.transition_score}")

                # Write chapter to output file
                if chapter.transition:
                    output_file.write("% TRANSITION\n")
                    for line in chapter.transition:
                        output_file.write(line + "\n")
                    output_file.write("\n")            
                output_file.write(f"% {'-' * 50}\n")
                output_file.write(f"% CHAPTER {chapter_nr} : SCORE = {chapter.moderated_score}\n")
                if previous_chapter:
                    output_file.write(f"% TRANSITION SCORE = {chapter.transition_score}\n")
                output_file.write(f"% {'-' * 50}\n")
                output_file.write(f"\chapter{{{chapter.title}}}\n\n")
                for line in chapter.moderated_sentences:
                    output_file.write(line + "\n")
                output_file.write("\n")
                output_file.flush()

                # Advance to the next chapter
                previous_chapter = chapter                
                chapter_nr += 1
                ctx = copy_ctx

            output_file.write(f"% Elapsed time : {time.perf_counter() - start:.1f} s\n\n")

# Paragraph Iterative Narrator
@dataclass
class TriadicParagraphNarrator:
    llm: TriadicLLM
    writer: TriadicWriter
    params: TriadicNarratorParams
    writer_params: WriterParams
    
    def process_book(self):
        print("Processing paragraph book")

        with open(self.params.output_filename, self.params.write_mode, encoding='utf-8-sig') as output_file: 
            start = time.perf_counter()
            
            ctx = self.writer.agent.new_context()
            if self.writer_params.cas_vector:
                ctx.set_cas_vector(self.writer_params.cas_vector)
            
            # Sliding window of previous paragraph lines
            previous_paragraph = []
            chapter_paragraphs = []
            chapter_nr = 1
            chapter_lines = 0
            chapter_scores = []
            
            while chapter_nr <= self.params.max_chapters:
                print(f"Chapter {chapter_nr} at line {chapter_lines} and paragraph {len(chapter_paragraphs)}")
                
                # Generate next paragraph
                copy_ctx = ctx.copy()
                story: WriterStory = self.writer.agent.write_paragraph(
                    chapter_lines, copy_ctx, self.writer_params)
                paragraph: List[str] = story.to_sentences()
                if len(paragraph) > self.params.max_paragraph_sentences or \
                   len(paragraph) < self.params.min_paragraph_sentences:
                    continue

                print(f"Generated paragraph has {len(paragraph)} lines")
                if self.params.draft:
                    moderated = paragraph
                else:
                    # Moderate the paragraph
                    for _ in range(self.params.max_retries):
                        fix_prompt = FIX_PARAGRAPH_PROMPT \
                            .replace("$PREVIOUS", " ".join(previous_paragraph)) \
                            .replace("$WORLD", self.params.world_prompt) \
                            + " ".join(paragraph)
                        moderated = self.llm.moderate(fix_prompt, f"WRITE-{chapter_nr}",
                            paragraph, self.params.max_tokens)
                        if len(moderated) > 1:
                            break
                        moderated = None                
                    if not moderated:
                        continue

                # Determine a score for the paragraph
                score = 0
                for _ in range(self.params.max_retries):
                    score = self.llm.score(moderated, "", self.params.max_tokens)
                    if score > 0:
                        break
                print(f"The paragraph has score {score}")
                if score < self.params.min_score:
                    continue                                                                

                # Check if paragraph is a good continuation
                if previous_paragraph:                    
                    check_prompt = DRAFT_CHECK_PROMPT \
                        .replace("$SEQ1", " ".join(previous_paragraph)) \
                        .replace("$SEQ2", " ".join(moderated))
                    transition_score = 0
                    for _ in range(self.params.max_retries):
                        transition_score = self.llm.score_prompt(check_prompt, self.params.max_tokens)
                        if transition_score > 0:
                            break
                    print(f"The paragraph has transition score {transition_score}")                            
                    if transition_score < self.params.min_transition_score:
                        continue
                else:
                    transition_score = 100

                # Add moderated paragraph to chapter
                print(f"Moderated paragraph has {len(moderated)} lines")                                    
                chapter_lines += len(paragraph)
                chapter_paragraphs.append(moderated)
                chapter_scores.append(score)
                chapter_scores.append(transition_score)
                
                # Reset the paragraph sliding window at start of each chapter
                if len(chapter_paragraphs) <= 1:
                    previous_paragraph = moderated.copy()
                else:
                    previous_paragraph += moderated                
                    previous_paragraph = previous_paragraph[-self.params.paragraph_sliding_window:]
                print(f"Chapter has {len(previous_paragraph)} previous paragraph lines")
                ctx = copy_ctx
                
                # Check if current chapter has ended
                if (story.chapter or chapter_lines >= self.params.max_chapter_lines) and \
                   len(chapter_paragraphs) >= self.params.min_paragraphs:
                    all_lines = []
                    for paragraph in chapter_paragraphs:
                        all_lines += paragraph
                    all_lines = all_lines[:self.params.paragraph_sliding_window]
                    
                    # Generate title using first paragraph only
                    for _ in range(self.params.max_retries):                            
                        title = self.llm.generate_title(all_lines, self.params.max_tokens)
                        title = title.replace('"', "")
                        if title != "Untitled":
                            break
                        title = None
                    if not title:
                        continue
                    
                    # Write chapter to output
                    output_file.write(f"% CHAPTER {chapter_nr}\n")
                    output_file.write(f"% SCORES = {chapter_scores}\n")
                    output_file.write(f"\chapter{{{title}}}\n\n")
                    for index, paragraph in enumerate(chapter_paragraphs):
                        output_file.write(f"% PARAGRAPH {index + 1}\n")                        
                        for line in paragraph:
                            output_file.write(line + "\n")
                        output_file.write("\n")
                    output_file.flush()
                    
                    # Move to next chapter
                    chapter_paragraphs = []
                    moderated_lines = []
                    chapter_nr += 1
                    chapter_lines = 0
                    chapter_scores = []
            
            output_file.write(f"% Elapsed time : {time.perf_counter() - start:.1f} s\n\n")

# Prompt Narrator
@dataclass
class TriadicPromptNarrator:
    llm: TriadicLLM
    writer: TriadicWriter
    params: TriadicNarratorParams
    writer_params: WriterParams
    start_chapter: TriadicNarratorChapter = None
    chapter_increment: int = 0

    def process_book(self) -> TriadicNarratorChapter:
        print("Processing prompt book")

        with open(self.params.output_filename, self.params.write_mode, encoding='utf-8-sig') as output_file:             
            start = time.perf_counter()

            ctx = self.writer.agent.new_context()
            if self.writer_params.cas_vector:
                ctx.set_cas_vector(self.writer_params.cas_vector)
            
            chapter_nr = 1
            previous_chapter = self.start_chapter
            
            while chapter_nr <= self.params.max_chapters:
                print(f"Generating chapter {chapter_nr + self.chapter_increment}")
                
                # Generate chapter
                copy_ctx = ctx.copy()
                story: WriterStory = self.writer.agent.write_chapter(
                    copy_ctx, self.writer_params)
                chapter = TriadicNarratorChapter(story.to_natural())
                print(f"Generated chapter has {len(chapter.original_sentences)} lines")
                
                # Determine chapter title
                chapter.title = None
                for _ in range(self.params.max_retries):
                    title = self.llm.generate_title(chapter.original_sentences, self.params.max_tokens)
                    title = title.replace('"', "")
                    if title != "Untitled":
                        chapter.title = title
                        break
                if not chapter.title:
                    continue
                print(f"The draft chapter title is {chapter.title}")

                # Determine a score for generated chapter
                chapter.generation_scores = []
                for _ in range(self.params.max_retries):
                    score = self.llm.score(chapter.original_sentences, chapter.title, self.params.max_tokens)
                    if score > 0:
                        chapter.generation_scores.append(score)
                        if score < self.params.min_draft_score or \
                            len(chapter.generation_scores) >= self.params.evaluations:
                            break
                if len(chapter.generation_scores) < self.params.evaluations:
                    continue
                min_score = min(chapter.generation_scores)
                print(f"Chapter draft score = {min_score} {chapter.generation_scores}")
                if min_score < self.params.min_draft_score:
                    continue
                
                if self.params.draft:
                    # Use the draft chapter without moderation
                    chapter.moderated_sentences = story.to_sentences()
                    chapter.transition = None
                    chapter.moderated_score = min_score
                    if previous_chapter:
                        old_moderated_sentences = previous_chapter.moderated_sentences.copy()
                else:
                    # Build a prompt from the draft chapter
                    summary_prompt = SUMMARY_PROMPT \
                        .replace("$TITLE", chapter.title) \
                        .replace("$WORLD", self.params.world_prompt)
                    chapter.prompt = None
                    for _ in range(self.params.max_retries):
                        prompt = self.llm.moderate(summary_prompt, f"PROMPT-{chapter_nr}",
                            chapter.original_sentences, self.params.max_tokens)
                        if len(prompt) >= self.params.min_prompt_sentences:
                            chapter.prompt = prompt
                            break                    
                    if not chapter.prompt:
                        continue
                    print(f"Chapter prompt lines = {len(chapter.prompt)}")

                    # Build a chapter from the prompt
                    chapter.moderated_sentences = None
                    for _ in range(self.params.max_retries):                        
                        moderated = self.llm.moderate(WRITE_PROMPT, f"WRITE-{chapter_nr}",
                            chapter.prompt, self.params.max_tokens)
                        if len(moderated) < self.params.min_chapter_sentences:
                            continue                
                        print(f"Chapter lines = {len(moderated)}")
                        
                        # Determine new chapter title
                        title = self.llm.generate_title(moderated, self.params.max_tokens)
                        title = title.replace('"', "")
                        if title == "Untitled":
                            continue
                        chapter.title = title
                        print(f"The chapter title is {chapter.title}")
                                            
                        # Determine a score for moderated chapter
                        chapter.moderated_score = 0
                        for _ in range(self.params.max_retries):
                            score = self.llm.score(moderated, chapter.title, self.params.max_tokens)
                            if score > 0:
                                chapter.moderated_score = score
                                break
                        print(f"The chapter has score {chapter.moderated_score}")
                        if chapter.moderated_score < self.params.min_score:
                            continue
                        chapter.moderated_sentences = moderated
                        break
                    if not chapter.moderated_sentences:
                        continue
                
                    # Determine a transition to previous chapter
                    chapter.transition = None
                    if previous_chapter:
                        old_moderated_sentences = previous_chapter.moderated_sentences.copy()
                        for _ in range(self.params.max_retries):
                            transition = bridge_chapters(self.llm, previous_chapter, chapter, self.params.max_tokens)
                            if len(transition) >= self.params.min_transition_sentences and \
                               len(transition) <= self.params.max_transition_sentences and \
                               transition[-1] != chapter.moderated_sentences[-1] and \
                                check_no_repetition(transition):
                                # indicate transition by double empty line
                                chapter.transition = transition
                                previous_chapter.moderated_sentences.extend(transition)
                                print(f"The previous chapter has a transition of {len(transition)} lines")
                                break

                # Determine if the new chapter is a good transition from previous chapter
                chapter.transition_score = 100
                if previous_chapter:
                    check_prompt = bridge_prompt(CHECK_PROMPT, previous_chapter, chapter)
                    for _ in range(self.params.max_retries):
                        score = self.llm.score_prompt(check_prompt, self.params.max_tokens)
                        chapter.transition_score = score
                        if score > 0:
                            break
                    if chapter.transition_score < self.params.min_transition_score:
                        # remove transition from previous chapter
                        previous_chapter.moderated_sentences = old_moderated_sentences
                        continue
                    print(f"The chapter has transition score {chapter.transition_score}")

                # Write chapter to output file
                if chapter.transition:
                    output_file.write("% TRANSITION\n")
                    for line in chapter.transition:
                        output_file.write(line + "\n")
                    output_file.write("\n")            
                output_file.write(f"% {'-' * 50}\n")
                output_file.write(f"% CHAPTER {chapter_nr + self.chapter_increment} : SCORE = {chapter.moderated_score}\n")
                output_file.write(f"% DRAFT SCORE = {min(chapter.generation_scores)}\n")
                if previous_chapter:
                    output_file.write(f"% TRANSITION SCORE = {chapter.transition_score}\n")
                output_file.write(f"% {'-' * 50}\n")
                output_file.write(f"\chapter{{{chapter.title}}}\n\n")
                for line in chapter.moderated_sentences:
                    output_file.write(line + "\n")
                output_file.write("\n")
                output_file.flush()
                
                # Advance to the next chapter
                previous_chapter = chapter                
                chapter_nr += 1
                ctx = copy_ctx

            output_file.write(f"% Elapsed time : {time.perf_counter() - start:.1f} s\n\n")
            return previous_chapter
            
# Transform Narrator
@dataclass
class TriadicTransformNarrator:
    llm: TriadicLLM
    model: str
    params: TriadicNarratorParams
    writer_params: WriterParams
    start_chapter: TriadicNarratorChapter = None

    def process_book(self):
        print("Processing transform book")

        # Create transform specific params
        transform_params: TriadicNarratorParams = TriadicNarratorParams(
            input_filename="",
            output_filename=self.params.output_filename,
            write_mode="a",
            world_prompt=self.params.world_prompt,
            max_chapters=1,
            max_retries=self.params.max_retries,
            draft=self.params.draft)
        
        # Create configuration for a small temporary agent
        configuration: Configuration = Configuration(self.model)
        configuration.first_hidden_size = 96
        configuration.other_hidden_size = 96
        configuration.token_embedding_dimension = 8
        configuration.token_embedding_amount = 1
        configuration.lemma_history = 16
        configuration.grammar_history = 16
        configuration.matrix_epochs = 0
        configuration.mlp_multiplier = 50

        # Build curriculum for chapters
        builder: AgentBuilder = AgentBuilder(configuration)
        environment: WriterEnvironment = builder.build_environment(configuration, "transform")
        curriculum: List[Curriculum] = builder.build_curriculum(environment, "book")
        chapters: List[Curriculum] = []
        for c in curriculum:
            chapters += c.split_by_chapters(self.params.min_chapter_sentences)
        print(f"chapters = {len(chapters)}")

        # Initialize chapters
        chapter_nr = 1        
        current_chapter = self.start_chapter

        # Create transformed book chapters
        for chapter in chapters:
            print(f"\n>>>>> CHAPTER {chapter_nr} <<<<<")
            
            # Create temporary agent
            agent: WriterAgent = WriterAgent(environment, self.model)
            writer: TriadicWriter = TriadicWriter(self.model, "transform")
            writer.agent = agent
            if chapter_nr == 1:
                agent.show()
            
            # Prepare training
            training_builder: TrainingBatchBuilder = TrainingBatchBuilder(agent)
            combined: Curriculum = training_builder.build_curriculum([chapter], 0)
            sentences = len(combined.sentences)
            print(f"sentences = {sentences}")

            # Train agent
            matrix_epochs = configuration.matrix_epochs
            print(f"Training matrix for {matrix_epochs} epochs")            
            agent.train_matrix(combined, matrix_epochs)
            mlp_epochs = configuration.mlp_multiplier * sentences
            print(f"Training MLP for {mlp_epochs} epochs")
            agent.train_mlp(combined, mlp_epochs)
            agent.evaluate_curriculum(combined)

            # Use prompt narrator to create chapter
            narrator: TriadicPromptNarrator = TriadicPromptNarrator(
                self.llm, writer, transform_params, self.writer_params,
                current_chapter, chapter_nr - 1)
            current_chapter = narrator.process_book()
            
            # Advance to next chapter
            chapter_nr += 1
            if chapter_nr > self.params.max_chapters:
                break

# ----- TRANSITION HELPERS -----

def bridge_prompt(prompt: str, first: TriadicNarratorChapter, second: TriadicNarratorChapter) -> str:
    return prompt \
        .replace("$TITLE1", first.title) \
        .replace("$SEQ1", " ".join(first.moderated_sentences)) \
        .replace("$TITLE2", second.title) \
        .replace("$SEQ2", " ".join(second.moderated_sentences))

def bridge_chapters(llm: TriadicLLM, first: TriadicNarratorChapter, second: TriadicNarratorChapter, max_tokens: int) -> List[str]:
    prompt = bridge_prompt(BRIDGE_PROMPT, first, second)
    transition = llm.generate(prompt, max_tokens)
    transition = transition.replace("'", "").replace('"', "")
    started = 0
    sentences = []
    
    for output_line in re.split(r'(?<=[.!?])\s+', transition):
        output_line = output_line.lstrip().rstrip()
        lower_line = output_line.lower()
        if "the begin" in lower_line:
            started += 1
        elif started == 2:
            if "the end" in lower_line:
                break
            sentences.append(output_line)
    
    return sentences

def check_no_repetition(transitions: List[str],
                        prefix_len: int = 10,
                        min_repeat: int = 5,
                        similarity_threshold: float = 0.85) -> bool:
    """
    Detects repetitive collapse in LLM transitions.
    Returns True if transitions are clean (no repetition), False if collapse detected.

    Parameters:
        transitions: list of generated lines
        prefix_len: number of characters to compare for prefix repetition
        min_repeat: number of consecutive lines needed to flag repetition
        similarity_threshold: semantic similarity threshold (0–1)
    """

    if len(transitions) < min_repeat:
        return True  # too short to detect collapse

    # --- 1. Check prefix repetition ---
    prefixes = [t[:prefix_len] for t in transitions]
    count = 1
    for i in range(1, len(prefixes)):
        if prefixes[i] == prefixes[i-1]:
            count += 1
            if count >= min_repeat:
                return False
        else:
            count = 1

    # --- 2. Check exact line repetition ---
    count = 1
    for i in range(1, len(transitions)):
        if transitions[i].strip() == transitions[i-1].strip():
            count += 1
            if count >= min_repeat:
                return False
        else:
            count = 1

    # --- 3. Check semantic similarity repetition ---
    # Uses difflib ratio to detect "same sentence with small changes"
    count = 1
    for i in range(1, len(transitions)):
        sim = difflib.SequenceMatcher(None, transitions[i], transitions[i-1]).ratio()
        if sim >= similarity_threshold:
            count += 1
            if count >= min_repeat:
                return False
        else:
            count = 1

    # --- 4. Check n-gram repetition (first 3 words) ---
    def first_words(line, n=3):
        return " ".join(line.split()[:n]).lower()

    ngrams = [first_words(t) for t in transitions]
    count = 1
    for i in range(1, len(ngrams)):
        if ngrams[i] == ngrams[i-1]:
            count += 1
            if count >= min_repeat:
                return False
        else:
            count = 1

    return True
