# tokens.py
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from uuid import UUID
from pathlib import Path
from torch import Tensor

import torch
import torch.nn.functional as F

import numpy as np
import math
import random
import json

# All possible grammar tokens
GRAMMAR_TOKENS = [
    "<VERB-PRESENT>",
    "<VERB-PRESENT-3S>",
    "<VERB-PRESENT-1S>",
    "<VERB-PAST>",
    "<VERB-ING>",
    "<VERB-INGV>",
    "<VERB-PERFECT>",
    "<NOUN>",
    "<NOUN-PLURAL>",
    "<PRON>",
    "<PRONA>",
    "<DET>",
    "<ADJ>",
    "<ADV>",
    "<ADP>",
    "<PART>",
    "<SCONJ>",
    "<CCONJ>",
    "<NUM>",
    "<PROPN>",
    "<X>",
    "<INTJ>",
    "<PERIOD>",
    "<COMMA>",
    "<EXCLAMATION>",
    "<QUESTION>",
    "<EOL>",
    "<SOC>",    
    "<SOP>"
]

GRAMMAR_EMBEDDING = {
    "<VERB-PRESENT-3S>": 1.0,
    "<VERB-PRESENT-1S>": 0.97,    
    "<VERB-PRESENT>": 0.95,
    "<VERB-PAST>": 0.93,
    "<VERB-PERFECT>": 0.92,
    "<VERB-INGV>": 0.91,     
    "<VERB-ING>": 0.9,
    "<NOUN-PLURAL>": 0.83,    
    "<NOUN>": 0.8,
    "<PROPN>": 0.75,    
    "<PART>": 0.7,    
    "<ADJ>": 0.6,
    "<ADV>": 0.5,    
    "<DET>": 0.4,    
    "<PRONA>": 0.32,    
    "<PRON>": 0.3,
    "<ADP>": 0.2,
    "<CCONJ>": 0.1,   
    "<SCONJ>": -0.1,
    "<NUM>": -0.3,
    "<INTJ>": -0.5,    
    "<X>": -0.6,
    "<COMMA>": -0.7,
    "<PERIOD>": -0.8,
    "<EXCLAMATION>": -0.83,
    "<QUESTION>": -0.85,
    "<SOP>": -0.9,
    "<SOC>": -0.93,       
    "<EOL>": -1.0
}

HISTORY_TOKENS = {
    "<VERB-PRESENT>",
    "<VERB-PRESENT-3S>",
    "<VERB-PRESENT-1S>",
    "<VERB-PAST>",
    "<VERB-ING>",
    "<VERB-INGV>",
    "<VERB-PERFECT>",
    "<NOUN>",
    "<NOUN-PLURAL>",
    "<PROPN>",
    "<ADJ>",
    "<ADV>"
}

TERMINAL_TOKENS = {
    "<PERIOD>",
    "<COMMA>",
    "<EXCLAMATION>",
    "<QUESTION>",
    "<EOL>",
    "<SOC>",
    "<SOP>"
}

END_PUNCTIATION_TOKENS = {
    "<PERIOD>",
    "<EXCLAMATION>",
    "<QUESTION>",
}

ALL_PUNCTIATION_TOKENS = {
    "<PERIOD>",
    "<EXCLAMATION>",
    "<QUESTION>",
    "<COMMA>"
}

# ============================================================
# Token Embedding 
# ============================================================

@dataclass(frozen=True)
class TokenEmbedding:
    embeddings: List[List[float]]

    def first(self) -> List[float]:
        return self.embeddings[0]

    def flatten(self) -> List[float]:
        result = []

        for embedding in self.embeddings:
            result.extend(embedding)

        return result

# ============================================================
# Token
# ============================================================

class Token:
    """
    Pure symbolic token:
    - text
    - deterministic ID
    """

    EOL = None
    NONE = None

    def __init__(self, text: str):
        self._text = text
        self._id = self._compute_id(text)

    @staticmethod
    def _compute_id(text: str) -> int:
        id_ = 0
        for ch in text:
            id_ = (id_ + ord(ch)) * 997
        return id_

    @staticmethod
    def _compute_embedding(
        id_: int,
        dimension: int,
        amount: int,
        normalize: bool = False
    ) -> TokenEmbedding:
        rng = random.Random((id_ * id_) * 321)

        embeddings = []

        for _ in range(amount):
            embedding = [
                rng.uniform(-1.0, 1.0)
                for _ in range(dimension)
            ]

            if normalize:
                norm = math.sqrt(sum(x * x for x in embedding))
                if norm > 0:
                    embedding = [
                        x / norm
                        for x in embedding
                    ]
            
            embeddings.append(embedding)

        return TokenEmbedding(
            embeddings=embeddings
        )

    # ------------------------------------------------------------
    # Token type checks
    # ------------------------------------------------------------
    def is_eol(self) -> bool:
        return self._text == "<EOL>"

    def is_chapter(self) -> bool:
        return self._text == "<SOC>"

    def is_paragraph(self) -> bool:
        return self._text == "<SOP>"

    def at_start(self) -> bool:
        return self.is_eol() or self.is_chapter() or self.is_paragraph()

    def is_terminal(self) -> bool:
        return self._text in TERMINAL_TOKENS

    def is_end_punctuation(self) -> bool:
        return self._text in END_PUNCTIATION_TOKENS

    def is_all_punctuation(self) -> bool:
        return self._text in ALL_PUNCTIATION_TOKENS

    def is_grammar(self) -> bool:
        return self._text[0] == '<'

    def is_lemma(self) -> bool:
        return self._text[0] != '<'

    # ------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------
    @property
    def text(self) -> str:
        return self._text

    @property
    def lower_text(self) -> str:
        return self._text.lower()

    @property
    def id(self) -> int:
        return self._id

    @property
    def grammar_index(self) -> Optional[int]:
        return self._grammar_index

    @grammar_index.setter
    def grammar_index(self, idx: int):
        self._grammar_index = idx

    @property
    def lemma_index(self) -> Optional[int]:
        return self._lemma_index

    @lemma_index.setter
    def lemma_index(self, idx: int):
        self._lemma_index = idx

    def __repr__(self):
        return self._text

    def __hash__(self):
        return hash(self._text)

    def __eq__(self, other):
        return isinstance(other, Token) and self._text == other._text

# Initialize static tokens
Token.EOL = Token("<EOL>") # end of line
Token.SOC = Token("<SOC>") # start of chapter
Token.SOP = Token("<SOP>") # start of paragraph
Token.PERIOD = Token("<PERIOD>")
Token.EXCLAMATION = Token("<EXCLAMATION>")
Token.QUESTION = Token("<QUESTION>")
Token.COMMA = Token("<COMMA>")
Token.NONE = Token("<NONE>")

# ============================================================
# TargetToken
# ============================================================

@dataclass
class TargetToken:
    grammar: Token
    lemma: Token
    key: int = field(init=False)

    def __post_init__(self):
        self.key = (self.grammar.id * 100_000_000) + self.lemma.id

    def get_key(self):
        return self.key

TargetToken.EOL = TargetToken(Token.EOL, Token.EOL)
TargetToken.PERIOD = TargetToken(Token.PERIOD, Token.PERIOD)

# ============================================================
# TokenLogit
# ============================================================

@dataclass(frozen=True)
class TokenLogit:
    token: TargetToken
    logit: float

# ============================================================
# TokenPage
# ============================================================

@dataclass
class TokenPage:
    uuid: UUID
    input_tokens: set
    output_tokens: List[TargetToken]
    position_dict: dict[int, int] = field(init=False)

    def __post_init__(self):
        # Set for fast membership checks
        self.position_dict = {}
        for position, token in enumerate(self.output_tokens):
            self.position_dict[token.key] = position

    def input_size(self) -> int:
        return len(self.input_tokens)

    def output_size(self) -> int:
        return len(self.output_tokens)

    def add_input_token(self, token: str):
        self.input_tokens.add(token)

    def has_input_token(self, token: str) -> bool:
        return token in self.input_tokens

    def add_output_token(self, token: TargetToken):
        if token.key not in self.position_dict:
            self.position_dict[token.key] = len(self.output_tokens)
            self.output_tokens.append(token)

    def has_output_token(self, token: TargetToken) -> bool:
        return token.key in self.position_dict

    def get_token_position(self, token: TargetToken) -> int:
        return self.position_dict.get(token.key, -1)

    def get_size_text(self) -> str:
        return f"{len(self.input_tokens)} -> {len(self.output_tokens)}"

# ============================================================
# TokenPages
# ============================================================

@dataclass
class TokenPages:
    pages: List[TokenPage] = field(default_factory=list)
    input_cache: Dict[str, TokenPage] = field(default_factory=dict)
    output_cache: Dict[TargetToken, TokenPage] = field(default_factory=dict)

    def __repr__(self):
        return repr(self.pages)

    def add_token_page(self, page: TokenPage):
        self.pages.append(page)

    def get_input_token_page(self, token: str) -> Optional[TokenPage]:
        if token in self.input_cache:
            return self.input_cache[token]
        for page in self.pages:
            if page.has_input_token(token):
                self.input_cache[token] = page
                return page
        return None

    def get_output_token_page(self, token: TargetToken) -> Optional[TokenPage]:
        if token in self.output_cache:
            return self.output_cache[token]
        for page in self.pages:
            if page.has_output_token(token):
                self.output_cache[token] = page
                return page
        return None
    
# ============================================================
# LearnedTokenEmbedding
# ============================================================

@dataclass
class LearnedTokenEmbedding:
    embedding: TokenEmbedding
        
    @staticmethod
    def create(token: Token, dimension: int, amount: int) -> "LearnedTokenEmbedding":
        embedding = Token._compute_embedding(token._id, dimension, amount)
        return LearnedTokenEmbedding(embedding)

    @staticmethod
    def create_from_id(token_id: int, dimension: int, amount: int) -> "LearnedTokenEmbedding":
        embedding = Token._compute_embedding(token_id, dimension, amount)
        return LearnedTokenEmbedding(embedding)

# ============================================================
# LemmaEmbeddingDictionary
# ============================================================

class LemmaEmbeddingDictionary:
    def __init__(self, dimension: int, amount: int):
        self.embeddings: Dict[int, LearnedTokenEmbedding] = {}
        self.normalized: Dict[int, Tensor] = {}
        self.dimension = dimension
        self.amount = amount

    def clear(self):
        self.embeddings.clear()
        self.normalized.clear()

    def get_embedding_for_key(self, key) -> LearnedTokenEmbedding:
        embedding = self.embeddings.get(key)
        if embedding:
            return embedding
        embedding = LearnedTokenEmbedding.create_from_id(key, self.dimension, self.amount)
        self.embeddings[key] = embedding
        return embedding

    def get_embedding(self, target: TargetToken) -> LearnedTokenEmbedding:
        return self.get_embedding_for_key(target.key)

    def get_normalized_for_key(self, key) -> Tensor:
        if not hasattr(self, "normalized"):
            self.normalized = {}
        norm = self.normalized.get(key)
        if norm is not None:
            return norm
        embedding = self.get_embedding_for_key(key).embedding.flatten()
        norm = torch.tensor(embedding, dtype=torch.float32)
        norm = F.normalize(norm, dim = 0)
        self.normalized[key] = norm
        return norm
    
    def get_normalized(self, target: TargetToken) -> Tensor:
        return self.get_normalized_for_key(target.key)

    def save(self, filename: str) -> None:
        data = {
            "dimension": self.dimension,
            "amount": self.amount,
            "embeddings": {
                str(key): embedding.embedding.embeddings
                for key, embedding in self.embeddings.items()
            }
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, filename: str) -> None:
        if not Path(filename).exists():
            return

        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)

        embeddings = data.get("embeddings", {})
        print(f"Loaded existing embeddings = {len(embeddings)}")

        for key_str, value in embeddings.items():
            key = int(key_str)

            self.embeddings[key] = LearnedTokenEmbedding(
                TokenEmbedding(value)
            )
