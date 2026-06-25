import llama_cpp
from llama_cpp import Llama

print(llama_cpp.__version__)

llm = Llama.from_pretrained(
	repo_id="unsloth/Qwen3.5-9B-GGUF",
	filename="Qwen3.5-9B-Q8_0.gguf",
    n_gpu_layers= -1,
    verbose     = True,
)
