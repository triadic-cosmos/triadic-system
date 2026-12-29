# writer_story.py
from dataclasses import dataclass, field
from typing import List, Set

from .tokens import Token, TargetToken

@dataclass
class WriterSentence:
    target_tokens: List[TargetToken]
    tokens: List[Token]
    natural: str
    fixed: str = field(init=False)
    
    def __post_init__(self):
        self.fixed = self.natural

@dataclass
class WriterStory:
    sentences: List[WriterSentence]

    def get_story(self) -> str:
        joined = " ".join([sentence.fixed for sentence in self.sentences])
        return joined
    
    def to_sentences(self) -> List[str]:
        result = []
        for sentence in self.sentences:
            line = sentence.fixed
            if line[0] == '$':
                line = line[2:]
            elif line[0] == '#':
                line = line[2:]
                result.append("")     
            result.append(line)
        return result
    
    def to_natural(self) -> List[str]:
        result = []
        indent = True
        for sentence in self.sentences:
            line = sentence.fixed
            if line[0] == '$' or line[0] == '#':
                line = line[2:]
                indent = True
            if indent:
                result.append("\t" + line)
                indent = False
            else:
                result.append(line)
        return result

# ------------------------------------------------------------
# Generation parameters
# ------------------------------------------------------------

@dataclass
class WriterParams:
    amount: int = 1 # number of books
    max_lines: int = 1000 # maximum lines per book
    min_lines_chapter: int = 20 # minimum lines per chapter
    max_lines_chapter: int = 40 # maximum lines per chapter
    min_lines_paragraph: int = 3 # minimum lines per paragraph
    max_lines_paragraph: int = 20 # maximum lines per paragraph
    min_words: int = 7 # minimum words per sentence
    max_words: int = 25 # maximum words per sentence
    max_chapters: int = 1000 # maximum number of chapters
    prompt: List[str] = None # prompt lines
    lemma_blacklist: Set[str] = None # blacklisted lemma set
    cas_vector: List[float] = None # cas vector
    max_tokens: int = 70 # maximum grammar + lemma tokens per sentence
    max_attempts: int = 1000000 # number of retry attempts to generate sentence
    first_top_k: int = 100 # amount of eligible tokens at start of a sentence
    top_k: int = 10 # amount of eligible tokens with highest score for sampling
    top_p: float = 0.1 # minimum fraction of highest probability that is eligible
    paragraph_boost: float = 0.8 # logit boost for start of paragraph token
    temperature: float = 0.1 # small scoring bias to equalize token scoring
    fix_grammar: bool = False # use a grammar fixer as post processing