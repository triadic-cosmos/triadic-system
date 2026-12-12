# writer_agent.py
from dataclasses import dataclass, field
from typing import List, Set, Dict, Optional
from collections import defaultdict

import torch
import torch.nn.functional as F

import statistics
import random
import pickle
import math

from .config import Configuration
from .writer_environment import WriterEnvironment
from .writer_story import WriterStory, WriterSentence, WriterParams
from .tokens import Token, TokenLogit, TargetToken
from .context import ContextWindow, ModelInput
from .glp_network import GlpNetwork, Evaluation
from .training import TrainingSampleSentence
from .curriculum import Curriculum, CurriculumSentence

GRAMMAR_CHECK = False

@dataclass
class TrainingStats:
    def __init__(self):
        self.matrix_epochs: int = 0
        self.mlp_epochs: int = 0

    def show(self):
        print(f"matrix training epochs = {self.matrix_epochs}")
        print(f"MLP training epochs = {self.mlp_epochs}")

@dataclass
class ModelEvaluation:
    matrix_epochs: int
    mlp_epochs: int
    percent: float
    avg_reciprocal_rank: float

    def is_improvement(self, previous: "ModelEvaluation") -> bool:
        if not previous:
            return True
        return self.percent - previous.percent >= 0.1 or \
               self.avg_reciprocal_rank - previous.avg_reciprocal_rank >= 0.01

    def show(self):
        print(f"\n=== Evaluation ===")
        print(f"matrix epochs = {self.matrix_epochs}")
        print(f"MLP epochs = {self.mlp_epochs}")
        print(f"top rank = {self.percent:.2f} %")            
        print(f"reciprocal avg = {self.avg_reciprocal_rank:.3f}")

@dataclass
class WriterAgent:
    environment: WriterEnvironment
    id: str
    
    rng: random.Random = field(init=False)
    configuration: Configuration = field(init=False)
    glp_network: GlpNetwork = field(init=False)
    training: TrainingStats = field(init=False)

    def __init__(self, environment: WriterEnvironment, id: str):
        self.environment = environment
        self.configuration = self.environment.configuration
        self.id = id
        self.rng = random.Random()
        self.glp_network = GlpNetwork(self.configuration)
        self.training = TrainingStats()

    def __str__(self):
        return f"[{self.id}]"

    def new_context(self) -> ContextWindow:
        return ContextWindow(self.configuration,
                             self.glp_network.lemma_embedding_dict)

    # ------------------------------------------------------------
    # Learning and curriculum training
    # ------------------------------------------------------------
                
    def train_matrix(self, curriculum: Curriculum, epochs: int):
        # Train all curriculum sentences in order
        for epoch in range(1, epochs + 1):
            for sentence in curriculum.sentences:
                self.glp_network.learn_sentence_matrix(sentence.sample)
            print(f"matrix epoch {epoch}")

        self.training.matrix_epochs += epochs

    def train_mlp(self, curriculum: Curriculum, random_epochs: int):
        # Train sentences using random order
        for epoch in range(1, random_epochs + 1):
            sentence: CurriculumSentence = curriculum.get_random_sentence(self.rng)
            self.glp_network.learn_sentence_mlp(sentence.sample)                
            if epoch % self.configuration.show_epochs_step == 0:
                print(epoch)

        self.training.mlp_epochs += random_epochs
    
    # ------------------------------------------------------------
    # Optimize embeddings with curriculum
    # ------------------------------------------------------------
    
    def optimize_embeddings(self, curriculum: Curriculum, alpha: float = 0.5):
        target_embeddings_map = dict()
        
        for sentence in curriculum.sentences:
            sample: TrainingSampleSentence = sentence.sample
            target_embeddings = self.glp_network.get_target_embeddings(sample)
            for index, tok in enumerate(sample.target_tokens):
                embedding = target_embeddings[index]
                if embedding:
                    if not tok.key in target_embeddings_map: 
                        target_embeddings_map[tok.key] = []
                    target_embeddings_map.get(tok.key).append(embedding)
        
        print(f"target embeddings = {len(target_embeddings_map)}")
        
        for k, v in target_embeddings_map.items():
            embedding = self.glp_network.lemma_embedding_dict.get_embedding_for_key(k)

            current_embedding = embedding.embedding

            if not v:
                continue

            dim = len(current_embedding)

            # Median predictor embedding per dimension
            median_embedding = [
                statistics.median(pred[i] for pred in v)
                for i in range(dim)
            ]

            # Blend old embedding with learned median embedding
            optimized_embedding = [
                current_embedding[i] * (1.0 - alpha)
                + median_embedding[i] * alpha
                for i in range(dim)
            ]

            # Replace embedding with optimized embedding
            embedding.embedding.clear()
            embedding.embedding.extend(optimized_embedding)
                                
    # ------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------

    def evaluate_curriculum(self, curriculum: Curriculum, verbose: bool = False) -> ModelEvaluation:
        sentences = 0
        samples = 0
        allowed = 0
        both_blocked = 0
        grammar_blocked = 0
        lemma_blocked = 0
        top_rank = 0
        not_top_rank = 0
        total_logit = 0
        candidates = []
        agreements = []
        ranks = []
        reciprocal = []
        relative = []
        
        for sentence in curriculum.sentences:
            sentences += 1
            evaluations: List[Evaluation] = self.glp_network.evaluate(sentence.sample)
            
            for evaluation in evaluations:
                samples += 1
                total_logit += evaluation.logit
                
                if evaluation.allowed:
                    allowed += 1
                if evaluation.grammar_blocked and evaluation.lemma_blocked:
                    both_blocked += 1
                if evaluation.grammar_blocked:
                    grammar_blocked += 1
                if evaluation.lemma_blocked:
                    lemma_blocked += 1                    
                if evaluation.rank <= 1:
                    top_rank += 1
                else:
                    not_top_rank += 1
                
                candidates.append(evaluation.candidates)
                ranks.append(evaluation.rank)
                reciprocal.append(1 / evaluation.rank)
                relative.append(evaluation.rank / evaluation.candidates)
                            
        if samples <= 0:
            print("No samples to evaluate!")
            return
            
        candidates.sort()
        ranks.sort()
        reciprocal.sort()
        relative.sort()
        
        median_index = samples // 2
        p10_index = samples // 10
        p90_index = (9 * samples) // 10
        percent = top_rank * 100 / samples        
        avg_reciprocal = sum(reciprocal) / samples

        evaluation = ModelEvaluation(
            self.training.matrix_epochs,
            self.training.mlp_epochs,
            percent, avg_reciprocal)

        if verbose:
            print(f"\n=== Evaluation ===")
            self.training.show()
            print(f"input size = {self.configuration.generator_token_input_size()}")
            print(f"output size = {self.configuration.token_embedding_dimension}")
            print("--- Curriculum ---")
            print(f"sentences = {sentences}")
            print(f"samples = {samples}")        
            print("--- Candidates ---")
            print(f"avg = {sum(candidates) / samples:.1f}")
            print(f"median = {candidates[median_index]}")
            print(f"max = {max(candidates)}")
            print("--- Rule Based ---")
            print(f"allowed = {allowed}")
            print(f"both blocked = {both_blocked}")
            print(f"grammar blocked = {grammar_blocked}")
            print(f"lemma blocked = {lemma_blocked}")
            print("--- Rank ---")
            print(f"avg = {sum(ranks) / samples:.1f}")
            print(f"median = {ranks[median_index]}")
            print(f"reciprocal avg = {avg_reciprocal:.3f}")
            print(f"reciprocal median = {reciprocal[median_index]:.3f}")
            print(f"relative avg = {sum(relative) / samples:.3f}")
            print(f"relative median = {relative[median_index]:.3f}")
            print("--- Top Rank ---")
            print(f"distance = {total_logit:.2f}")            
            print(f"percent = {percent:.2f} %")            
            print(f"top = {top_rank}")
            print(f"not top = {not_top_rank}")
        else:
            evaluation.show()
            
        return evaluation

    # ------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------

    def show(self, full = False):
        print(f"\n=== Statistics ===")
        self.training.show()        
        print(f"matrix = {self.configuration.generator_token_input_size()} x {self.configuration.token_embedding_dimension}")
        print(f"page structure = {self.configuration.get_previous_token_classification()}")
        print(f"page count = {len(self.glp_network.page_list)}")
        
        if full:
            steps = [10000, 1000, 100, 10, 2, 1]
            counts = [0] * len(steps)
            for page in self.glp_network.page_list:
                size = page.output_size()
                for index, step in enumerate(steps):
                    if size >= step:
                        counts[index] += 1
                        break
            amounts = []
            for index, step in enumerate(steps):
                if counts[index] > 0:
                    if step == 1:
                        amounts.append(f"deterministic = {counts[index]}")
                    else:
                        amounts.append(f"{step}+ = {counts[index]}")
            print(f"page candidates = {', '.join(amounts)}")

    def show_target(self):
        target_tokens = list(self.glp_network.get_target_tokens())
        print(f"total targets = {len(target_tokens)}")
        
        while len(target_tokens) > 0:
            first = target_tokens.pop(0)
            first_embedding = self.glp_network.lemma_embedding_dict.get_embedding(first).embedding
            first_tensor = torch.tensor(first_embedding, dtype=torch.float32)
            first_tensor = F.normalize(first_tensor, p=2, dim=0)
            similar_tokens = []
            
            for t in target_tokens:
                other_embedding = self.glp_network.lemma_embedding_dict.get_embedding(t).embedding
                other_tensor = torch.tensor(other_embedding, dtype=torch.float32)
                other_tensor = F.normalize(other_tensor, p=2, dim=0)
                score1 = float(torch.dot(first_tensor, other_tensor))
                score2 = torch.mean(torch.abs(other_tensor - first_tensor))
                if score1 >= 0.2 and score2 < 0.2:
                    similar_tokens.append(t)
                
            for t in similar_tokens:
                target_tokens.remove(t)
            
            print(f"{first.lemma} = {len(similar_tokens)}")

    def show_matrix(self):
        print("\n=== Predictor Matrix Stats ===")
        
        with torch.no_grad():
            for index, m in enumerate(self.glp_network.predictor_matrices):
                print(f"--- Predictor Matrix {index} ---")
                row_norms = m.norm(dim=1)
                col_norms = m.norm(dim=0)
                print(f"l2 norm       : {torch.norm(m):.4f}")
                print(f"row norm mean : {row_norms.mean():.4f}")
                print(f"row norm max  : {row_norms.max():.4f}")
            
    # ------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------

    def save_embeddings(self, path: str):
        self.glp_network.lemma_embedding_dict.save(path)

    def load_embeddings(self, path: str):
        self.glp_network.lemma_embedding_dict.load(path)

    def save(self, path: str):
        # do not store determistic embeddings
        self.glp_network.lemma_embedding_dict.clear()
        state = {
            "id": self.id,
            "config": self.configuration,
            "glp_network": self.glp_network,
            "training": self.training
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @staticmethod
    def load(environment: WriterEnvironment, path: str) -> "WriterAgent":
        with open(path, "rb") as f:
            state = pickle.load(f)

        agent = WriterAgent(environment, state["id"])
        agent.configuration = state["config"]
        agent.glp_network = state["glp_network"]
        agent.training = state["training"]
                
        print(f"Loaded agent {agent.id}.")
        agent.show(True)
        return agent

    # ------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------

    def propose_token(self, params: WriterParams, model_input: ModelInput) -> Optional[TokenLogit]:
        outputs: List[TokenLogit] = self.glp_network.propose(params, model_input)

        if not outputs:
            return None

        if len(outputs) == 1:
            return outputs[0]

        # filtered output with blacklisted lemma list
        if params.lemma_blacklist:
            outputs = [o for o in outputs if o.token.lemma.text not in params.lemma_blacklist]
            if len(outputs) == 0:
                return None
            if len(outputs) == 1:
                return outputs[0]
            
        # top-k pairs
        if model_input.window.last_token().at_start():
            candidates = outputs[:params.first_top_k]
        else:        
            candidates = outputs[:params.top_k]
        temperature = params.temperature
        logits = [c.logit for c in candidates]
        min_logit = min(logits)
        logits = [l - min_logit + temperature for l in logits] 
        
        # determine probabilities
        total = sum(logits)
        if total == 0:
            probs = logits
        else:
            probs = [e / total for e in logits]
            
        # top-p pairs
        min_prob = probs[0] * params.top_p
        probs = [p for p in probs if p >= min_prob]
        if len(probs) == 1:
            return candidates[0]        
        candidates = candidates[:len(probs)]

        # select a candidate using probabilities
        selected = self.rng.choices(candidates, weights=probs, k=1)[0]

        # return full TokenLogit (grammar + lemma + logit)
        return selected

    def generate_sentence(
            self, params: WriterParams,
            model_input: ModelInput, sentences: List[str]) -> WriterSentence:
        generated_targets: List[TargetToken] = []
        generated: List[Token] = []
        ctx: ContextWindow = model_input.window

        for _ in range(params.max_tokens):
            proposal: TokenLogit = self.propose_token(params, model_input)
            if proposal is None:
                break

            # check if token is end of line
            if proposal.token.grammar.is_eol():
                generated.append(Token.EOL)
                
                # grammar validation on canonical tokens
                if self.environment.grammar.basic_validate_grammar_tokens(generated):
                    natural = self.environment.grammar.convert_from_canonical_tokens(generated)
            
                    # semantic validation
                    if self.environment.semantic.validate(params, sentences, natural):
                        return WriterSentence(generated_targets, generated, natural)

                # failed quality check
                return None

            generated_targets.append(proposal.token)
            ctx.add_target_token(proposal.token)
            generated.append(proposal.token.grammar)
            if proposal.token.lemma.is_lemma():
                generated.append(proposal.token.lemma)
            
        return None

    def fix_story(self, story: WriterStory):
        for sentence in story.sentences:
            # Applies some basic fixing rules to solve common issues
            fixed = sentence.natural            
            fixed = fixed.replace(" n't", " not")
            fixed = fixed.replace(" '", "'")
            fixed = fixed.replace(" a a", " an a")
            fixed = fixed.replace(" to are"," to be")
            fixed = fixed.replace(" woulds", " would")
            fixed = fixed.replace("I going", "I'm going")
            fixed = fixed.replace(" america", " America")
            sentence.fixed = fixed
            # Check with grammar checker if there are any other potential issues
            # Grammar fixing can be canon breaking and replace words incorrectly
            if GRAMMAR_CHECK:        
                grammar_fixed = self.environment.grammar.fix_grammar(fixed)
                if grammar_fixed != fixed:
                    print(f"<{fixed}")                
                    print(f">{grammar_fixed}")
    
    def update_context(self, ctx: ContextWindow, sentence: WriterSentence):
        ctx.update_sentence_memory(sentence.target_tokens)
        ctx.start_sentence()        
        
    def write_paragraph(self, chapter_lines: int, ctx: ContextWindow, params: WriterParams) -> WriterStory:
        chapter_divider = self.configuration.chapter_divider
        paragraph_lines = 0
        paragraph_divider = self.configuration.paragraph_divider
        sentences = []
        writer_sentences = []
        chapter: bool = False

        for _ in range(params.max_attempts):
            # Initialize model input
            ctx.clear_current_sentence()            
            line_position = [chapter_lines / chapter_divider, paragraph_lines / paragraph_divider]
            allow_paragraph = paragraph_lines >= params.min_lines_paragraph
            allow_chapter = chapter_lines >= params.min_lines_chapter and allow_paragraph
            model_input = ModelInput(ctx, line_position, allow_chapter, allow_paragraph)
            
            # Generate next sentence
            sentence = self.generate_sentence(params, model_input, sentences)
            if not sentence:
                continue
 
            # Check for new chapter or paragraph
            first_grammar = sentence.target_tokens[0].grammar
            if first_grammar.is_chapter():
                # Next chapter is reached                
                chapter = True
                break
            if first_grammar.is_paragraph():
                # Next paragraph is reached
                break
            
            # Update sentences
            sentences.append(sentence.natural)
            writer_sentences.append(sentence)
            self.update_context(ctx, sentence)
            chapter_lines += 1
            paragraph_lines += 1
        
        story = WriterStory(writer_sentences)
        story.chapter = chapter
        self.fix_story(story)
        return story
                
    def write_chapter(self, ctx: ContextWindow, params: WriterParams) -> WriterStory:
        chapter_lines = 0
        chapter_divider = self.configuration.chapter_divider
        paragraph_lines = 0
        paragraph_divider = self.configuration.paragraph_divider
        sentences = []
        writer_sentences = []

        for _ in range(params.max_attempts):
            # Initialize model input
            ctx.clear_current_sentence()            
            line_position = [chapter_lines / chapter_divider, paragraph_lines / paragraph_divider]
            allow_paragraph = paragraph_lines >= params.min_lines_paragraph
            allow_chapter = chapter_lines >= params.min_lines_chapter and allow_paragraph
            model_input = ModelInput(ctx, line_position, allow_chapter, allow_paragraph)
            
            # Generate next sentence
            sentence = self.generate_sentence(params, model_input, sentences)
            if not sentence:
                continue
            if sentence.tokens[0].text == Token.SOC.text:
                # Next chapter is reached
                break            
            sentences.append(sentence.natural)
            writer_sentences.append(sentence)
            self.update_context(ctx, sentence)
            if len(sentences) >= params.max_lines_chapter:
                break

            # Update the line number
            if sentence.tokens[0].text == Token.SOP.text:
                chapter_lines += 1
                paragraph_lines = 0
            else:
                chapter_lines += 1
                paragraph_lines += 1
            
        story = WriterStory(writer_sentences)
        self.fix_story(story)
        return story

    def write_story(
        self,
        prefix: str,
        ctx: ContextWindow,
        params: WriterParams
    ) -> WriterStory:
        
        chapters: int = 0
        line_nr: int = 0
        chapter_lines = 0
        chapter_divider = self.configuration.chapter_divider
        paragraph_lines = 0
        paragraph_divider = self.configuration.paragraph_divider

        # Prompt injection
        if params.prompt is not None and len(params.prompt) > 0:
            for prompt_line in params.prompt:
                raw_tokens = self.environment.grammar.convert_to_canonical_tokens(prompt_line)
                tokens = [self.token_dictionary.add_and_get(t.text) for t in raw_tokens]
                self.update_context_tokens(ctx, tokens)

        sentences = []
        writer_sentences = []

        print("> generating", end=" ")

        # Generate story line per line
        for _ in range(params.max_attempts):
            ctx.clear_current_sentence()

            line_position = [chapter_lines / chapter_divider, paragraph_lines / paragraph_divider]
            allow_paragraph = paragraph_lines >= params.min_lines_paragraph
            allow_chapter = chapter_lines >= params.min_lines_chapter and allow_paragraph
            model_input = ModelInput(ctx, line_position, allow_chapter, allow_paragraph)

            # Generate sentence
            sentence = self.generate_sentence(params, model_input, sentences)
            if not sentence:
                continue

            # Log progress
            print(f"{line_nr}", end=" ")

            # Update story
            sentences.append(sentence.natural)
            writer_sentences.append(sentence)

            # Update context window
            self.update_context(ctx, sentence)

            # Update line information
            line_nr += 1
            if sentence.tokens[0].text == Token.SOC.text or \
               chapter_lines >= params.max_lines_chapter:
                # remove all sentences of chapter
                sentences.clear()
                chapter_lines = 0
                paragraph_lines = 0
                chapters += 1
                if line_nr + params.min_lines_chapter > params.max_lines or \
                   chapters >= params.max_chapters:
                    # Remove the new chapter
                    writer_sentences.pop()
                    break
                if sentence.tokens[0].text != Token.SOC.text:
                    # Remove paragraph token if present
                    if sentence.tokens[0].text == Token.SOP.text:
                        sentence.target_tokens.pop(0)
                        sentence.tokens.pop(0)
                        sentence.natural = sentence.natural[2:]
                    sentence.target_tokens.insert(0, TargetToken(Token.SOC, Token.SOC))
                    sentence.tokens.insert(0, Token.SOC)
                    sentence.natural = "$ " + sentence.natural
            elif sentence.tokens[0].text == Token.SOP.text:
                chapter_lines += 1
                paragraph_lines = 0
            else:
                chapter_lines += 1
                paragraph_lines += 1

        print("done")

        # Build final story
        story = WriterStory(writer_sentences)

        # Grammar fix (canonical → natural)
        self.fix_story(story)

        print(f"{prefix}. {story.get_story()}")
        return story

    def build_output(self, output_path: str, params: WriterParams):
        index = 1

        with open(output_path, "w", encoding="utf-8-sig") as file:            
            while index <= params.amount:
                # Create new context
                ctx = self.new_context()
                if params.cas_vector:
                    print(f"Using CAS vector: {params.cas_vector}")
                    ctx.set_cas_vector(params.cas_vector)

                # Generate story
                story = self.write_story(
                    prefix=f"OUTPUT-{index}",
                    ctx=ctx,
                    params=params)

                # Write sentences to output
                file.write(f"========== OUTPUT {index} ==========\n")
                
                chapter = 1
                title = True
                for sentence in story.sentences:
                    line = sentence.fixed
                    if line[0] == '$':
                        line = line[2:]
                        title = True                        
                    elif line[0] == '#':
                        line = line[2:]                        
                        if not title:
                            file.write("\n")
                    if title:
                        file.write(f"\n   CHAPTER {chapter}.\n\n")     
                        title = False
                        chapter += 1
                    file.write(line + "\n")

                file.write("\n")
                index += 1
