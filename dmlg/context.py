# context.py
from dataclasses import dataclass, field
from typing import List

from .tokens import Token, TargetToken, GRAMMAR_EMBEDDING
from .config import Configuration

# ============================================================
# Token History
# ============================================================

@dataclass
class TokenHistory:
    lemma_embedding_dict: any
    divider: float
    lemma_amount: int
    grammar_amount: int
    context_dimension: int

    def clear_position(self):
        self.position = 0

    def clear(self):
        empty_lemma = self.lemma_embedding_dict.get_context_embedding(
            TargetToken.EOL, self.context_dimension)
        empty_grammar = GRAMMAR_EMBEDDING["<EOL>"]
        self.lemma_tokens = empty_lemma * self.lemma_amount
        self.grammar_tokens = [empty_grammar] * self.grammar_amount
        self.clear_position()
            
    def add(self, token: TargetToken):
        self.position += 1        
        emb_grammar = GRAMMAR_EMBEDDING[token.grammar.text]
        if emb_grammar:        
            emb_lemma = self.lemma_embedding_dict.get_context_embedding(
                token, self.context_dimension)
            self.lemma_tokens = emb_lemma + self.lemma_tokens[:-len(emb_lemma)]
            self.grammar_tokens.pop(-1)
            self.grammar_tokens.insert(0, emb_grammar)
    
    def get(self):
        cur_pos = self.position / self.divider
        return self.lemma_tokens + self.grammar_tokens + [cur_pos]
    
    def copy(self) -> "TokenHistory":
        copy = TokenHistory(self.lemma_embedding_dict, self.divider,
                            self.lemma_amount, self.grammar_amount,
                            self.context_dimension)
        copy.lemma_tokens = self.lemma_tokens.copy()
        copy.grammar_tokens = self.grammar_tokens.copy()
        copy.position = self.position
        return copy
     
# ============================================================
# Context Window
# ============================================================

@dataclass
class ContextWindow:
    configuration: Configuration
    lemma_embedding_dict: any
        
    def __post_init__(self):
        self._cas_vector = []
        self._current_tokens = []
        self._key_tokens = []
        self._sentence_memory = []
        
        self._backup_token_history = TokenHistory(
            self.lemma_embedding_dict,
            self.configuration.position_divider,
            self.configuration.lemma_history,
            self.configuration.grammar_history,
            self.configuration.context_embedding_dimension)
        self._backup_token_history.clear()

        self.clear_current_sentence()

    def clear_current_sentence(self):
        self._current_tokens = []
        self._key_tokens = [Token.EOL.text] * self.configuration.previous_tokens
        self._token_history = self._backup_token_history.copy()
        self._token_history.clear_position()
        
    def start_sentence(self):
        self.clear_current_sentence()

    def previous_key(self) -> str:
        return ":".join(self._key_tokens)

    def last_token(self) -> Token:
        if self._current_tokens:
            return self._current_tokens[-1].lemma
        return Token.EOL
    
    def last_target_token(self) -> TargetToken:
        if self._current_tokens:
            return self.current_tokens[-1]
        return TargetToken.EOL

    def forelast_token(self) -> Token:
        if self._current_tokens:
            last: TargetToken = self._current_tokens[-1]
            if last.lemma.is_lemma():
                return last.grammar
            if len(self._current_tokens) == 1:
                return Token.EOL
            forelast: TargetToken = self._current_tokens[-2]
            return forelast.lemma
        return Token.EOL
    
    def add_target_token(self, token: TargetToken):
        self._current_tokens.append(token)
        self._token_history.add(token)
        self._key_tokens.pop(0)
        self._key_tokens.append(token.lemma.text)

    def update_sentence_memory(self, sentence: List[TargetToken]):
        # create new backup at start of sentence
        self._backup_token_history = self._token_history.copy()        
        # sentence memory is currently unused
        self._sentence_memory = [] 
    
    def copy(self) -> "ContextWindow":
        ctx: ContextWindow = ContextWindow(self.configuration, self.lemma_embedding_dict)

        ctx._current_tokens = self._current_tokens.copy()
        ctx._key_tokens = self._key_tokens.copy()
        ctx._token_history = self._token_history.copy()
        ctx._backup_token_history = self._backup_token_history.copy()
        ctx._sentence_memory = self._sentence_memory.copy()        
        ctx._cas_vector = self._cas_vector
        
        return ctx
        
    def set_cas_vector(self, cas_vector: List[float]):
        self._cas_vector = cas_vector
    
    @property
    def position(self) -> int:
        return self._token_history.position
        
    @property
    def cas_vector(self) -> List[float]:
        return self._cas_vector
    
    @property
    def current_tokens(self) -> List[TargetToken]:
        return self._current_tokens
            
    def get_token_history_embedding(self) -> List[float]:
        return self._token_history.get()
        
    def get_sentence_memory_embedding(self) -> List[float]:
        return self._sentence_memory
           
# ============================================================
# ModelInput
# ============================================================

@dataclass(frozen=True)
class ModelInput:
    window: ContextWindow
    line_position: List[float]
    allow_chapter: bool
    allow_paragraph: bool
    
    def copy(self) -> "ModelInput":
        return ModelInput(self.window.copy(), self.line_position, True, True)

# ============================================================
# InputEncoder
# ============================================================

@dataclass(frozen=True)
class InputEncoder:
    def encode_token(self, model_input: ModelInput) -> List[float]:
        history_embedding = model_input.window.get_token_history_embedding()
        sentence_embedding = model_input.window.get_sentence_memory_embedding()
        line_position = model_input.line_position
        cas_vector = model_input.window.cas_vector

        return (
            history_embedding
            + sentence_embedding
            + line_position
            + cas_vector
        )
