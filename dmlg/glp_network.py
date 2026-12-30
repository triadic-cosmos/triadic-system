# glp_network.py
from dataclasses import dataclass, field
from typing import List
from uuid import uuid4
from torch import Tensor

import random
import torch
import torch.nn.functional as F

from .config import Configuration
from .writer_story import WriterParams
from .context import ModelInput, InputEncoder
from .matrix_predictor import MatrixPredictor
from .neural_predictor import NeuralPredictor
from .training import TrainingSampleSentence
from .tokens import (
    Token,
    TargetToken,
    TokenLogit,
    TokenPage,
    LemmaEmbeddingDictionary
)

# ============================================================
# Evaluation
# ============================================================

@dataclass
class Evaluation:
    target: TargetToken
    candidates: int
    logit: float
    rank: int

# ============================================================
# GlpNetwork
# ============================================================

@dataclass
class GlpNetwork:
    configuration: Configuration
    encoder: InputEncoder = field(init=False)

    predictors: List = field(default_factory=list) 

    lemma_embedding_dict: LemmaEmbeddingDictionary = field(init=False)

    page_list: List[TokenPage] = field(default_factory=list)
    pages: dict = field(default_factory=dict)
    
    def __post_init__(self):
        self.encoder = InputEncoder()
        self.lemma_embedding_dict = self.create_lemma_embedding_dictionary()
        
    # ------------------------------------------------------------
    # Token conversion
    # ------------------------------------------------------------

    def get_target_tokens(self) -> set:
        output_tokens = set()
        for p in self.page_list:
            output_tokens.update(p.output_tokens)
        return output_tokens

    def add_to_page(self, tt: TargetToken, prev_lemma: str):
        page = self.pages.get(prev_lemma)
        if page is None:
            page = TokenPage(prev_lemma)
            self.pages[prev_lemma] = page
            self.page_list.append(page)
        page.add_output_token(tt)

    def convert_to_target_tokens(self, tokens: List[Token]) -> List[TargetToken]:
        previous_tokens: List[str] = [Token.EOL.text] * self.configuration.previous_tokens
        grammar_token = None
        target_tokens = []
        
        for token in tokens:
            if token.is_terminal():
                if grammar_token:
                    print(f"Grammar token without lemma {grammar_token}!")
                    grammar_token = None
                # Do not convert end of line token
                if token.is_eol():
                    continue
                target_token = TargetToken(token, token)                 
                target_tokens.append(target_token)                
                self.add_to_page(target_token, ":".join(previous_tokens))
                previous_tokens.pop(0)
                previous_tokens.append(token.text)
            elif token.is_grammar():
                if grammar_token:
                    print(f"Grammar token without lemma {grammar_token}!")
                grammar_token = token
            elif not grammar_token:
                print(f"Lemma token without grammar {token}!")
            else:
                target_token: TargetToken = TargetToken(grammar_token, token)
                target_tokens.append(target_token)
                self.add_to_page(target_token, ":".join(previous_tokens))
                previous_tokens.pop(0)
                previous_tokens.append(token.text)
                grammar_token = None

        return target_tokens

    def remove_target_tokens(self, tokens: List[TargetToken]):
        previous_tokens: List[str] = [Token.EOL.text] * self.configuration.previous_tokens
        for token in tokens:
            if token.grammar.is_eol():
                break
            key = ":".join(previous_tokens)
            if not key in self.pages:
                continue
            page: TokenPage = self.pages[key]
            page.remove_output_token(token)
            if page.output_size() == 0:
                self.pages.pop(key)
            previous_tokens.pop(0)
            previous_tokens.append(token.lemma.text)
        
    def has_branching(self, tokens: List[TargetToken], minimum: int) -> bool:
        previous_tokens: List[str] = [Token.EOL.text] * self.configuration.previous_tokens
        for token in tokens:
            if token.grammar.is_eol():
                return False
            previous_tokens.pop(0)
            previous_tokens.append(token.lemma.text)
            page: TokenPage = self.pages.get(":".join(previous_tokens))
            if not page:
                return False
            if page.output_size() >= minimum:
                return True
        return False

    def create_lemma_embedding_dictionary(self) -> LemmaEmbeddingDictionary:
        return LemmaEmbeddingDictionary(self.configuration.token_embedding_dimension)
    
    # ------------------------------------------------------------
    # Predictors
    # ------------------------------------------------------------
    
    def add_matrix_predictor(self):
        predictor = MatrixPredictor(self.configuration, self.encoder)
        self.predictors.append(predictor)
    
    def add_neural_predictor(self):
        predictor = NeuralPredictor(self.configuration, self.encoder)
        self.predictors.append(predictor)
        
    def learn_sentence(self, samples: List[TrainingSampleSentence]):
        self.predictors[-1].learn_sentence(self.lemma_embedding_dict, samples)
    
    # ------------------------------------------------------------
    # Get target embeddings for training samples
    # ------------------------------------------------------------

    def get_target_embeddings(self, sample: TrainingSampleSentence) -> List[List[float]]:
        target_embeddings = []        
        model_input = sample.model_input.copy()
        cas_vector = model_input.window.cas_vector        
        model_input.window.start_sentence()
        
        for target in sample.target_tokens:
            target_embedding = None
            page: TokenPage = self.pages.get(model_input.window.previous_key(), self.page_list[0])

            # Skip a fully deterministic choice
            if len(page.output_tokens) > 1:
                # Infer to get target embedding                
                encoded_input = self.encoder.encode_token(model_input)                
                prediction = self.propose_cas(encoded_input, cas_vector)
                target_embedding = prediction.tolist()
                    
            model_input.window.add_target_token(target)
            target_embeddings.append(target_embedding)
        
        return target_embeddings

    # ------------------------------------------------------------
    # Evaluate model with a curriculum sentence
    # ------------------------------------------------------------

    def evaluate(self, sample: TrainingSampleSentence) -> List[Evaluation]:
        evaluations = []
        model_input = sample.model_input.copy()
        cas_vector = model_input.window.cas_vector
        model_input.window.start_sentence()
                        
        for target in sample.target_tokens:
            # Encode input and advance context
            page: TokenPage = self.pages.get(model_input.window.previous_key(), self.page_list[0])
            encoded_input = self.encoder.encode_token(model_input)
            model_input.window.add_target_token(target)

            # Skip a fully deterministic choice
            if len(page.output_tokens) <= 1:
                continue            
 
            # Get candidates from page
            filtered_candidates = page.output_tokens
                    
            # Skip very small and very large candidates sets        
            num_candidates = len(filtered_candidates)
            if num_candidates <= 2 or num_candidates > self.configuration.evaluation_max_candidates:
                continue
            
            # Infer proposal
            prediction = self.propose_cas(encoded_input, cas_vector)

            # Score all output tokens
            mlp_logits: List[float] = []
            target_logit: float = None
            
            # Check all possible output tokens for page
            for tok in filtered_candidates:
                norm: Tensor = self.lemma_embedding_dict.get_normalized(tok)
                mlp_logit = torch.dot(prediction, norm)
                
                if tok == target:
                    # target candidate logits
                    target_logit = mlp_logit
                else:
                    # other candidate logits
                    mlp_logits.append(mlp_logit)

            # Create evaluation
            if target_logit and mlp_logits:
                mlp_logits.sort(reverse=True)
                mlp_distance = target_logit - mlp_logits[0]
                mlp_rank = rank(mlp_logits, target_logit)
                                    
                evaluations.append(Evaluation(
                    target, num_candidates,
                    mlp_distance, mlp_rank))
            else:
                evaluations.append(Evaluation(
                    target, len(filtered_candidates), 0, 1))
                 
        return evaluations

    # ------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------

    def propose_cas(self, encoded_input, cas_vector) -> Tensor:
        with torch.no_grad():        
            input_vec = torch.tensor([encoded_input], dtype=torch.float32)

            # Ignore CAS with only a single predictor
            if len(self.predictors) == 1:
                return normalize(self.predictors[0].propose(input_vec))

            prediction = torch.zeros(
                self.configuration.token_embedding_dimension,
                dtype=input_vec.dtype, device=input_vec.device)
     
            if cas_vector:
                cas_len = len(cas_vector)
                pred_len = len(self.predictors) 
                if cas_len != pred_len:
                    raise Exception(f"CAS vector length {cas_len} does not match {pred_len} predictors") 
     
                for i, cas_value in enumerate(cas_vector):
                    if cas_value != 0:
                        predictor = self.predictors[i]
                        prediction += normalize(predictor.propose(input_vec)) * cas_value
            else:
                for predictor in self.predictors:
                    prediction += normalize(predictor.propose(input_vec))
                                            
            return normalize(prediction)
        
    def propose(self, params: WriterParams, model_input: ModelInput):
        # Deterministic end of line after end punctuation
        if model_input.window.last_token().is_end_punctuation():
            return [TokenLogit(TargetToken.EOL, 1.0)]
        
        min_tokens = params.min_words
        
        # Infer proposal
        encoded_input = self.encoder.encode_token(model_input)
        prediction = self.propose_cas(encoded_input, model_input.window.cas_vector)

        # Find all eligible candidates
        page: TokenPage = self.pages.get(model_input.window.previous_key(), self.page_list[0])        
        candidates = page.output_tokens
        norms = [self.lemma_embedding_dict.get_normalized(tok) for tok in candidates]

        # Check amount of candidates
        if len(candidates) == 0:
            return None
        if len(candidates) == 1:
            return [TokenLogit(token=candidates[0], logit = 1.0)]
                   
        # Calculate logits for all candidates
        norm_matrix = torch.stack(norms)
        logits = norm_matrix @ prediction

        # Create all eligible target token pairs
        page_pairs = [
            TokenLogit(token=tok, logit=float(logits[i]) + \
                       (params.paragraph_boost if tok.grammar.is_paragraph() else 0))
            for i, tok in enumerate(candidates)
        ]
        
        # Sort pairs and return
        page_pairs.sort(key=lambda t: t.logit, reverse=True)
        return page_pairs

# Normalize tensor
def normalize(prediction):
    prediction = torch.clamp(prediction, -10.0, 10.0)
    return F.normalize(prediction, dim = 0)

# Determine rank
def rank(logits, logit) -> int:
    return sum(l > logit for l in logits) + 1
