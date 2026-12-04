import time
import random

class DenseModel:
    """Simulates a traditional dense architecture (e.g., Qwen 27B) where all parameters are active per token."""
    def __init__(self, name="Qwen3.8 27B Dense", active_params_b=27):
        self.name = name
        self.active_params_b = active_params_b

    def forward_step(self, token_count):
        # Dense models scale compute linearly with full parameter count
        time.sleep(token_count * 0.005)
        return token_count * 12.5 # Simulated tokens per second

class MoEModel:
    """Simulates a Sparse Mixture of Experts architecture (e.g., Qwen4 35B-A3B) with active subset."""
    def __init__(self, name="Qwen4 35B-A3B MoE", total_params_b=35, active_params_b=3):
        self.name = name
        self.total_params_b = total_params_b
        self.active_params_b = active_params_b

    def forward_step(self, token_count):
        # MoE routes tokens to a subset of parameters, reducing compute per token
        time.sleep(token_count * 0.002)
        return token_count * 31.2 # Simulated higher tokens per second due to sparse activation

def run_benchmark():
    print("--- Coding Agent Inference Speed Benchmark ---")
    print("Comparing Dense vs Mixture of Experts (MoE) for multi-step agent tasks.\n")
    
    dense = DenseModel()
    moe = MoEModel()
    
    # Simulate typical coding agent trajectory step counts
    agent_steps = [50, 150, 300]
    
    for steps in agent_steps:
        print(f"-> Simulating agent task with {steps} reasoning tokens:")
        
        # Dense Model Benchmark
        start_time = time.time()
        dense_tps = dense.forward_step(steps)
        dense_duration = time.time() - start_time
        print(f"   [{dense.name}] Time: {dense_duration:.3f}s | Speed: ~{dense_tps/dense_duration:.1f} tok/s")
        
        # MoE Model Benchmark
        start_time = time.time()
        moe_tps = moe.forward_step(steps)
        moe_duration = time.time() - start_time
        print(f"   [{moe.name}] Time: {moe_duration:.3f}s | Speed: ~{moe_tps/moe_duration:.1f} tok/s")
        
        speedup = dense_duration / moe_duration
        print(f"   => MoE Speedup Factor: {speedup:.2f}x faster\n")

if __name__ == "__main__":
    run_benchmark()
