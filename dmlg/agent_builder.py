# agent_builder.py
from dataclasses import dataclass, field
from os.path import isdir, join
from os import listdir, mkdir
from pathlib import Path
from typing import List

from .grammar import GrammarEngine
from .semantic import SemanticEngine
from .config import Configuration
from .context import ContextWindow
from .writer_story import WriterParams
from .writer_agent import WriterAgent, ModelInput
from .writer_environment import WriterEnvironment
from .curriculum import Curriculum, CurriculumSentence
from .tokens import TokenPage
from .training import TrainingSampleSentence

DATA_FOLDER: str = "../triadic-data/toy-system/toy-system-v14/"
MODEL_FILENAME: str = "_model.bin"
EMBEDDING_FILENAME: str = "_embedding.json"
TOKEN_FOLDER_FILENAME: str = "token"
TOKENS_FILENAME: str = "_tokens.txt"
OUTPUT_FILENAME: str = "_output.txt"
BACKUP_EXTENSION: str = ".bak"

@dataclass
class TrainingBatchBuilder:
    agent: WriterAgent

    def build_sentence(self, sentence: CurriculumSentence, line_position: List[float], context: ContextWindow):
        # Create model input
        model_input = ModelInput(context.copy(), line_position, True, True)
            
        # Convert to target tokens
        target_tokens: List[TargetToken] = \
            self.agent.glp_network.convert_to_target_tokens(sentence.tokens)
            
        # Update context
        for token in target_tokens:
            context.add_target_token(token)
        context.update_sentence_memory(target_tokens)
        context.start_sentence()

        # Create training sample
        sentence.sample = TrainingSampleSentence(model_input, target_tokens)
            
    # remove singleton sentences from curriculum
    def cleanup_curriculum(self, curriculum: Curriculum) -> Curriculum:
        cleaned = Curriculum()
        count = 0
        for pos, sentence in enumerate(curriculum.sentences):
            sample: TrainingSampleSentence = sentence.sample
            if self.agent.glp_network.has_branching(sample.target_tokens, 2):
                cleaned.sentences.append(sentence)
            else:
                self.agent.glp_network.remove_target_tokens(sample.target_tokens)
                count += 1
        print(f"Removed sentences = {count}")
        return cleaned
            
    def build_curriculum(self, curriculum_list: List[Curriculum], cas_vector_size: int = 0) -> Curriculum:
        combined_curriculum = Curriculum()
        total_samples: int = 0

        for pos, curriculum in enumerate(curriculum_list):
            print(f"Building curriculum {pos + 1} with {len(curriculum.sentences)} sentences")
            chapter_line: int = 0
            paragraph_line: int = 0
            chapter_divider: int = self.agent.configuration.chapter_divider
            paragraph_divider: int = self.agent.configuration.paragraph_divider
            context = self.agent.new_context()
            if cas_vector_size > 0:
                cas_vector = [0] * cas_vector_size
                cas_vector[pos] = 1.0
                print(f"CAS vector : {cas_vector}")
                context.set_cas_vector(cas_vector)
            
            for sentence in curriculum.sentences:
                if sentence.starts_chapter():
                    chapter_line = 0
                    paragraph_line = 0
                if sentence.starts_paragraph():
                    paragraph_line = 0
                line_position = [chapter_line / chapter_divider,
                                 paragraph_line / paragraph_divider]                                
                self.build_sentence(sentence, line_position, context)
                total_samples += len(sentence.sample.target_tokens)
                chapter_line += 1
                paragraph_line += 1
                combined_curriculum.sentences.append(sentence)
                            
        print(f"Total {total_samples} unique samples in {len(combined_curriculum.sentences)} sentences")
        if self.agent.configuration.cleanup_curriculum:
            return self.cleanup_curriculum(combined_curriculum)
        return combined_curriculum
    
@dataclass
class AgentBuilder:
    configuration: Configuration
    grammar: GrammarEngine = field(init=False)
    semantic: SemanticEngine = field(init=False)
    
    def __post_init__(self):
        self.grammar = GrammarEngine(self.configuration)
        self.semantic = SemanticEngine(self.configuration)
    
    def environment_path(self, environment: WriterEnvironment) -> str:
        return DATA_FOLDER + environment.configuration.name + "/"
        
    def curriculum_filename(self, environment: WriterEnvironment, curriculum: str) -> str:
        return self.environment_path(environment) + curriculum + ".txt"

    def curriculum_folder_filename(self, environment: WriterEnvironment, curriculum: str) -> str:
        return self.environment_path(environment) + curriculum

    def model_filename(self, environment: WriterEnvironment) -> str:
        return self.environment_path(environment) + environment.prefix + MODEL_FILENAME

    def embedding_filename(self, environment: WriterEnvironment) -> str:
        return self.environment_path(environment) + environment.prefix + EMBEDDING_FILENAME
        
    def output_filename(self, params: WriterParams, environment: WriterEnvironment) -> str:
        return self.environment_path(environment) + environment.prefix + OUTPUT_FILENAME

    def load_or_create_agent(self, environment: WriterEnvironment) -> WriterAgent:
        name = environment.configuration.name
        if Path(self.model_filename(environment)).is_file():
            print(f"Loading existing agent {name}!")
            agent = WriterAgent.load(environment, self.model_filename(environment))
        else:
            print(f"Creating new agent {name}.")
            agent = WriterAgent(environment, name)
        agent.load_embeddings(self.embedding_filename(environment))
        return agent
        
    def build_curriculum(self, environment: WriterEnvironment, name: str) -> List[Curriculum]:
        book_folder_filename = self.curriculum_folder_filename(environment, name)
        token_folder_filename = self.curriculum_folder_filename(environment, TOKEN_FOLDER_FILENAME)

        # read original book files
        if isdir(book_folder_filename):
            book_files = [f for f in listdir(book_folder_filename) if f.endswith(".txt") and not "_tokens" in f]
        else:
            book_files = []
        
        # create token folder if not present
        if not isdir(token_folder_filename):
            mkdir(token_folder_filename)
        
        # original book files are not present, use the available tokenized versions
        if len(book_files) == 0:
            book_files = [f.replace("_tokens", "") for f in listdir(token_folder_filename) if f.endswith(".txt") and "_tokens" in f]   
        print(f"curriculum files = {len(book_files)}")

        curriculum_list = []
        for curriculum_filename in book_files:
            preprocessed_filename = join(token_folder_filename, curriculum_filename).replace(".txt","_tokens.txt")
            curriculum = Curriculum()
            if Path(preprocessed_filename).is_file():
                curriculum.read_prepocessed(preprocessed_filename, environment)
                print(f"Read preprocessed curriculum from {preprocessed_filename}.")
            else:
                book_filename = join(book_folder_filename, curriculum_filename)
                curriculum.read_curriculum(book_filename, environment)
                curriculum.write_curriculum(preprocessed_filename)
                print(f"Created curriculum from {curriculum_filename}.")
            curriculum_list.append(curriculum)

        return curriculum_list

    def build_environment(self, configuration: Configuration, prefix: str) -> WriterEnvironment:
        environment = WriterEnvironment(configuration, self.grammar, self.semantic, prefix)
        return environment
    
    def train_agent(self, environment: WriterEnvironment, curriculum: List[Curriculum], evaluate: bool = False):
        print("Training agent from curriculum...")
        
        agent: WriterAgent = self.load_or_create_agent(environment)
        
        training_builder: TrainingBatchBuilder = TrainingBatchBuilder(agent)
        combined_curriculum: Curriculum = training_builder.build_curriculum(
            curriculum, self.configuration.get_cas_vector_size())

        sentences = len(combined_curriculum.sentences)
        matrix_epochs = environment.configuration.matrix_epochs
        matrix_epochs -= agent.training.matrix_epochs
        mlp_epochs = environment.configuration.mlp_epochs_multiplier * sentences
        mlp_epochs -= agent.training.mlp_epochs
        print(f"matrix epochs = {matrix_epochs}")
        print(f"MLP epochs = {mlp_epochs}")

        if matrix_epochs > 0:
            print("\n>>>>> Matrix Training <<<<<")
            agent.train_matrix(combined_curriculum, matrix_epochs)
            agent.save(self.model_filename(environment))
            
        if mlp_epochs > 0:
            print("\n>>>>> MLP Training <<<<<")
            agent.train_mlp(combined_curriculum, mlp_epochs)        
            agent.save(self.model_filename(environment))
            agent.show()
            if evaluate:
                agent.evaluate_curriculum(combined_curriculum, True)
    
    def optimize_agent(self, environment: WriterEnvironment, curriculum: List[Curriculum], max_epochs: int = 0):
        print("Optimizing agent from curriculum...")

        agent: WriterAgent = self.load_or_create_agent(environment)
        agent.save_embeddings(self.embedding_filename(environment) + BACKUP_EXTENSION)

        training_builder: TrainingBatchBuilder = TrainingBatchBuilder(agent)
        combined_curriculum: Curriculum = training_builder.build_curriculum(
            curriculum, self.configuration.get_cas_vector_size())

        agent.optimize_embeddings(combined_curriculum)
        agent.save_embeddings(self.embedding_filename(environment))

    def evaluate_agent(self, environment: WriterEnvironment, curriculum: List[Curriculum], verbose: bool = False):
        print("Evaluating agent from curriculum...")

        agent: WriterAgent = self.load_or_create_agent(environment)
        
        training_builder: TrainingBatchBuilder = TrainingBatchBuilder(agent)
        combined_curriculum: Curriculum = training_builder.build_curriculum(
            curriculum, self.configuration.get_cas_vector_size())        
        
        agent.evaluate_curriculum(combined_curriculum, verbose)
