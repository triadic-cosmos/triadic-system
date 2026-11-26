# config.py
from dataclasses import dataclass, field
from typing import List

@dataclass
class Configuration:
    name: str

    # ------------------------------------------------------------
    # GLP model parameters
    # ------------------------------------------------------------
    first_hidden_size: int = 128
    other_hidden_size: int = 128
    token_embedding_dimension: int = 16
    token_embedding_amount: int = 1
    position_embedding_dimension: int = 48
    total_pages: int = 1000000
    max_page_input_size: int = 1
    
    # ------------------------------------------------------------
    # Context parameters
    # ------------------------------------------------------------
    position_divider = 30
    paragraph_divider = 50
    lemma_history: int = 12
    grammar_history: int = 12

    # ------------------------------------------------------------
    # Curriculum parameters
    # ------------------------------------------------------------
    no_roundtrip: bool = True
    max_sentences: int = 100000
    min_sentence_length: int = 10

    # ------------------------------------------------------------
    # Training parameters
    # ------------------------------------------------------------
    matrix_multiplier = 20
    mlp_multiplier = 20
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
    def get_embedding_size(self) -> int:
        return self.token_embedding_dimension * self.token_embedding_amount
    
    def generator_token_history_size(self) -> int:
        # current sentence position (1)
        return self.lemma_history * self.token_embedding_dimension + \
               self.grammar_history + 1

    def get_cas_vector_size(self) -> int:
        if hasattr(self, "cas_vector_size"):
            return self.cas_vector_size
        return 0

    def generator_token_input_size(self) -> int:
        # line position (1) + paragraph position (1) = 2
        return self.generator_token_history_size() + \
               self.get_cas_vector_size() + 2
