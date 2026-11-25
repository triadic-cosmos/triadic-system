# Merge existing models into a new model
from engine.triadic_writer import TriadicWriter

from dmlg import (
    Configuration,
    AgentBuilder,
    GlpNetwork,
    WriterAgent,
    WriterEnvironment,
)

MODELS = ["planet", "planet"]
PREFIXES = ["base1", "base2"]
WEIGHTS = [1.0, 1.0] 

OUTPUT_MODEL = "planet"
OUTPUT_PREFIX = "base12"
HIDDEN_SIZE = 128

# Main
writers = []
for index in range(len(MODELS)):
    writers.append(TriadicWriter(MODELS[index], PREFIXES[index]))

networks = [writer.agent.glp_network for writer in writers]

for network in networks:
    if HIDDEN_SIZE > network.configuration.first_hidden_size:
        network.glp_network = network.glp_network.upscale(HIDDEN_SIZE)

configuration: Configuration = Configuration(OUTPUT_MODEL)
configuration.first_hidden_size = HIDDEN_SIZE
configuration.other_hidden_size = HIDDEN_SIZE

builder: AgentBuilder = AgentBuilder(configuration)
environment: WriterEnvironment = builder.build_environment(configuration, OUTPUT_PREFIX)

merged = builder.load_or_create_agent(environment)
merged.glp_network = GlpNetwork.merge_networks(configuration, networks, WEIGHTS)
merged.save(builder.model_filename(environment))
merged.show(True)
