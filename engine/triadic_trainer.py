# triadic_trainer.py
from dataclasses import dataclass

from dmlg import (
    GrammarEngine,
    SemanticEngine,
    WriterAgent,
    Curriculum,
    WriterEnvironment,
    AgentBuilder,
    Configuration
)

@dataclass
class TriadicTrainer:
    def train(self, name: str, prefix: str):
        print("Reading curriculums...")
        configuration = Configuration(name)
        builder = AgentBuilder(configuration)
        environment = builder.build_environment(configuration, prefix)
        curriculums: List[str] = builder.list_curriculums(environment, "train")
        agent: WriterAgent = builder.load_or_create_agent(environment)

        # Train curriculums one by one
        for curriculum_name in curriculums:
            print(f"\n===== Training curriculum {curriculum_name} =====")            
            curriculum = builder.get_curriculum(environment, "train", curriculum_name)
            builder.train_agent(agent, [curriculum])

    def optimize(self, name:str, prefix: str):
        print("Reading curriculum...")       
        configuration = Configuration(name)        
        builder = AgentBuilder(configuration)
        environment = builder.build_environment(configuration, prefix)
        curriculums: List[str] = builder.list_curriculums(environment, "train")
        agent: WriterAgent = builder.load_or_create_agent(environment)

        print("Optimizing agent...")
        # Optimize curriculums one by one
        for curriculum_name in curriculums:
            print(f"\n===== Optimize curriculum {curriculum_name} =====")            
            curriculum = builder.get_curriculum(environment, "train", curriculum_name)
            builder.optimize_agent(agent, [curriculum])

    def evaluate(self, name: str, prefix: str, verbose: bool = False):
        print("Reading curriculum...")        
        configuration = Configuration(name)
        builder = AgentBuilder(configuration)
        environment = builder.build_environment(configuration, prefix)
        curriculums: List[str] = builder.list_curriculums(environment, "train")
        agent: WriterAgent = builder.load_or_create_agent(environment)

        # Train curriculums one by one
        for curriculum_name in curriculums:
            print(f"\n===== Evaluating curriculum {curriculum_name} =====")            
            curriculum = builder.get_curriculum(environment, "train", curriculum_name)
            builder.evaluate_agent(agent, [curriculum], verbose)
