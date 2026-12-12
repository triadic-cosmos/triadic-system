# semantic.py
from typing import List
from dataclasses import dataclass
import string
import re

from .config import Configuration
from .rulebased import BAD_START, BAD_END
from .writer_story import WriterParams

VERBOSE = False
OVERLAP_CHARACTERS = 20

@dataclass
class SemanticEngine:
    configuration: Configuration
        
    def _clean(self, sentence: str) -> List[str]:
        cleaned = sentence.strip().translate(str.maketrans("", "", string.punctuation))
        return cleaned.lower().split()

    def _log(self, message: str):
        if VERBOSE:
            print(message)

    def validate(self, params: WriterParams, previous: List[str], sentence: str) -> bool:
        # strip control characters
        if sentence.startswith("$"):
           sentence = sentence[2:]
        if sentence.startswith("#"):
            sentence = sentence[2:]
        
        # check if sentence ends with punctuation
        if not (sentence.endswith(".") or sentence.endswith("!") or sentence.endswith("?")):
            self._log("PUNCTUATION")
            return False
        
        # avoid leftover control tokens
        if sentence.count("<") > 0:
            self._log("CONTROL")
            return False
                
        words = self._clean(sentence)

        # minimum and maximum number of words
        nr_words = len(words)
        if nr_words < params.min_words:
            self._log("MIN_LENGTH")
            return False
        
        if nr_words > params.max_words:
            # can happen, this is not logged as error condition
            return False

        # forbidden starts of sentences
        first = words[0]
        if first in BAD_START:
            self._log("START")
            return False
        
        # forbidden ends of sentences
        last = words[-1]
        if last in BAD_END:
            self._log("END")
            return False

        # check if sentence is already generated before
        for prev in previous:
            if prev == sentence:
                self._log("PREVIOUS")
                return False
        
        # check if first part of sentence overlaps with the previous sentence
        if previous and previous[-1][:OVERLAP_CHARACTERS] == sentence[:OVERLAP_CHARACTERS]:
            return False

        # word repeat (at least 2x)
        for i in range(len(words) - 1):
            if words[i] == words[i+1]:
                self._log("A A")
                return False

        # repeat with intermediate word (A B A B)
        for i in range(len(words) - 3):
            if words[i] == words[i+2] and words[i+1] == words[i+3]:
                self._log("A B A B")
                return False

        # trigram repeat (A B C A B C)
        for i in range(len(words) - 5):
            if words[i:i+3] == words[i+3:i+6]:
                self._log("A B C A B C")
                return False
            
        return True
