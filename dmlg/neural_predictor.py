# neural_predictor.py
from dataclasses import dataclass, field
from typing import List
from torch import Tensor

import torch
import torch.nn.functional as F

from .context import ModelInput, InputEncoder
from .training import TrainingSampleSentence
from .tokens import LemmaEmbeddingDictionary
from .config import Configuration
from .neural import NeuralNetwork

@dataclass
class NeuralPredictor:
    configuration: Configuration
    encoder: InputEncoder
    neural_network: NeuralNetwork = field(init=False)
    
    def __post_init__(self):
        input_size = self.configuration.generator_token_input_size()
        hidden_size = self.configuration.hidden_size        
        output_size = self.configuration.token_embedding_dimension
        self.neural_network = NeuralNetwork(input_size, hidden_size, output_size)

    def propose(self, input_vector: Tensor) -> Tensor:
        return self.neural_network(input_vector).squeeze(0)
        
    def learn_sentence(self, lemma_embedding_dict: LemmaEmbeddingDictionary, samples: List[TrainingSampleSentence]):        
        # Initialize inputs and targets
        mlp_inputs = []
        mlp_targets = []
                                       
        for sample in samples:
            # Initialize model input
            model_input = sample.model_input.copy()
            model_input.window.start_sentence()
            
            # Build inputs and outputs from target tokens
            for target in sample.target_tokens:
                encoded_input = self.encoder.encode_token(model_input)
                
                mlp_target = lemma_embedding_dict.get_embedding(target).embedding
                model_input.window.add_target_token(target)
                                
                # Add input and target
                mlp_inputs.append(encoded_input) 
                mlp_targets.append(mlp_target)
        
        # Train MLP network
        mlp_input = torch.tensor(mlp_inputs, dtype=torch.float32)
        mlp_target = torch.tensor(mlp_targets, dtype=torch.float32)
        mlp_target = F.normalize(mlp_target, dim = 1)        
        mlp_pred = self.neural_network(mlp_input)
        mlp_pred = torch.clamp(mlp_pred, -10, 10)
        mlp_pred = F.normalize(mlp_pred, dim = 1)
        loss = len(mlp_inputs) - F.cosine_similarity(mlp_pred, mlp_target).sum()
        self.neural_network.opt.zero_grad()
        loss.backward()
        self.neural_network.opt.step()
