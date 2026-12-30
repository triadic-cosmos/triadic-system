# matrix_predictor.py
from dataclasses import dataclass, field
from typing import List
from torch import Tensor

import torch

from .context import ModelInput, InputEncoder
from .training import TrainingSampleSentence
from .tokens import LemmaEmbeddingDictionary
from .config import Configuration

@dataclass
class MatrixPredictor:
    configuration: Configuration
    encoder: InputEncoder
    predictor_matrix: Tensor = field(init=False)
    
    def __post_init__(self):
        input_size = self.configuration.generator_token_input_size()
        output_size = self.configuration.token_embedding_dimension        
        self.predictor_matrix = torch.empty(output_size, input_size)
        torch.nn.init.normal_(self.predictor_matrix, mean=0.0, std=0.01)

    def propose(self, input_vector: Tensor) -> Tensor:
        return self.predictor_matrix @ input_vector.squeeze()
    
    def learn_sentence(self, lemma_embedding_dict: LemmaEmbeddingDictionary, samples: List[TrainingSampleSentence]):
        # Configuration
        learning_rate = self.configuration.matrix_learning_rate
        decay = self.configuration.matrix_decay
                
        # Update prediction matrix
        with torch.no_grad():
            for sample in samples:
                # Initialize model input
                model_input = sample.model_input.copy()
                model_input.window.start_sentence()
                
                for target in sample.target_tokens:
                    # Input vector
                    encoded_input = self.encoder.encode_token(model_input)
                    model_input.window.add_target_token(target)                
                    input_vec = torch.tensor([encoded_input], dtype=torch.float32)
                    
                    # Output vectors
                    embedding = lemma_embedding_dict.get_embedding(target).embedding
                    output_vec = torch.tensor([embedding], dtype=torch.float32)
                    
                    # Calculate delta
                    delta_matrix = (
                        learning_rate *
                        torch.outer(output_vec.squeeze(), input_vec.squeeze())
                    )

                    # Update matrix
                    self.predictor_matrix = delta_matrix + self.predictor_matrix * decay

            self.predictor_matrix = self.predictor_matrix.detach()
