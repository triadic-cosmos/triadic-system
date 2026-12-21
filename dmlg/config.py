# config.py
from dataclasses import dataclass, field
from typing import List

CLASSIFICATIONS = [
    "unigram", "bigram", "trigram", "quadrigram", "pentagram", "hexagram"
]

@dataclass
class Configuration:
    name: str

    # ------------------------------------------------------------
    # GLP model parameters
    # ------------------------------------------------------------
    first_hidden_size: int = 256
    other_hidden_size: int = 256
    token_embedding_dimension: int = 48
    context_embedding_dimension: int = 12
    
    # ------------------------------------------------------------
    # Context parameters
    # ------------------------------------------------------------
    position_divider = 30
    chapter_divider = 100
    paragraph_divider = 30
    lemma_history: int = 128
    grammar_history: int = 128
    previous_tokens: int = 4

    # ------------------------------------------------------------
    # Curriculum parameters
    # ------------------------------------------------------------
    no_roundtrip: bool = True
    cleanup_curriculum: bool = True
    max_sentences: int = 100000
    min_sentence_length: int = 10

    # ------------------------------------------------------------
    # Training parameters
    # ------------------------------------------------------------
    matrix_epochs = 1
    mlp_epochs_multiplier = 20
    show_epochs_step: int = 1000
    matrix_decay: float = 0.99999
    matrix_learning_rate: float = 0.001

    # ------------------------------------------------------------
    # Evaluation parameters
    # ------------------------------------------------------------
    evaluation_max_candidates: int = 100

    # ------------------------------------------------------------
    # Derived sizes
    # ------------------------------------------------------------

    def get_previous_token_classification(self) -> str:
        if self.previous_tokens > 6:
            return f"{self.previous_tokens}-gram"
        elif self.previous_tokens < 1:
            return "invalid"
        else:
            return CLASSIFICATIONS[self.previous_tokens]

    def generator_token_history_size(self) -> int:
        # current sentence position (1)
        return self.lemma_history * self.context_embedding_dimension + \
               self.grammar_history + 1

    def get_cas_vector_size(self) -> int:
        if hasattr(self, "cas_vector_size"):
            return self.cas_vector_size
        return 0

    def generator_token_input_size(self) -> int:
        # line position (1) + paragraph position (1) = 2
        return self.generator_token_history_size() + \
               self.get_cas_vector_size() + 2
