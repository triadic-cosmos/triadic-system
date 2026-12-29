# triadic_trainer.py
from dataclasses import dataclass
from typing import List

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
    def train(self, name: str, prefix: str, dataset: dict):
        print("Reading curriculums...")
        configuration = Configuration(name)
        builder = AgentBuilder(configuration)
        environment = builder.build_environment(configuration, prefix)
        agent: WriterAgent = builder.load_or_create_agent(environment)

        # Train curriculums one by one
        for dataset_name, curriculums in dataset.items():
            for curriculum_name in curriculums:
                print(f"\n===== Training curriculum {curriculum_name} =====")            
                curriculum = builder.get_curriculum(environment, dataset_name, curriculum_name)
                builder.train_agent(agent, [curriculum])

    def optimize(self, name:str, prefix: str, dataset: dict):
        print("Reading curriculum...")       
        configuration = Configuration(name)        
        builder = AgentBuilder(configuration)
        environment = builder.build_environment(configuration, prefix)
        agent: WriterAgent = builder.load_or_create_agent(environment)

        # Optimize curriculums one by one
        print("Optimizing agent...")        
        for dataset_name, curriculums in dataset.items():
            for curriculum_name in curriculums:
                print(f"\n===== Optimize curriculum {curriculum_name} =====")            
                curriculum = builder.get_curriculum(environment, dataset_name, curriculum_name)
                builder.optimize_agent(agent, [curriculum])

    def evaluate(self, name: str, prefix: str, dataset: dict, verbose: bool = False):
        print("Reading curriculum...")        
        configuration = Configuration(name)
        builder = AgentBuilder(configuration)
        environment = builder.build_environment(configuration, prefix)
        agent: WriterAgent = builder.load_or_create_agent(environment)

        # Evaluate curriculums one by one
        for dataset_name, curriculums in dataset.items():
            for curriculum_name in curriculums:
                print(f"\n===== Evaluating curriculum {curriculum_name} =====")            
                curriculum = builder.get_curriculum(environment, dataset_name, curriculum_name)
                builder.evaluate_agent(agent, [curriculum], verbose)

    def combine(self, name: str, prefix: str, models: List[str]):
        print("Combining agents...")
        configuration = Configuration(name)
        builder = AgentBuilder(configuration)        
        environment = builder.build_environment(configuration, prefix)
        agent: WriterAgent = builder.load_or_create_agent(environment)
        
        for model in models:
            model_conf = Configuration(model)
            model_builder = AgentBuilder(model_conf)
            model_environment = model_builder.build_environment(model_conf, prefix)
            model_agent: WriterAgent = model_builder.load_or_create_agent(model_environment)
            agent.add_agent(model_agent)            
            
        agent.save(builder.model_filename(environment))
