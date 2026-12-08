from tqdm import tqdm
import numpy as np
import tracemalloc
import statistics
import time
import torch


class Profiling:
    def __init__(self):
        self.benchmark = False
        self.token_num_original = 0
        self.token_num_input = 0
        self.token_nums = []
        self.token_nums_dataset = []
        self.activate = True


    def benchmark_mode(self):
        self.reset()
        self.benchmark = True

        token_nums_dataset = np.array(self.token_nums_dataset)
        token_nums_avg = token_nums_dataset.mean(axis=0, dtype=int)

        self.layer_drop_tokens = token_nums_avg[:-1] - token_nums_avg[1:]
        self.token_num_input_avg = token_nums_avg[0]


    def reset(self):
        if len(self.token_nums):
            self.token_nums_dataset.append(self.token_nums)
        self.token_nums = []


    def get_token_num_input(self):
        return self.token_num_input_avg

    def get_drop_ratio(self):
        token_num_input = self.token_num_original
        token_num_output = self.token_nums[-1] # 9020 > 1268 > ... & 466, 466...
        return 1 - token_num_output / token_num_input

    def add_token_num(self, token_num):
        if self.activate:
            token_num = int(sum(token_num) / len(token_num)) if type(token_num) == list else token_num
            self.token_nums.append(token_num)

    def register_original_token_num(self, token_num):
        if self.activate:
            token_num = int(sum(token_num) / len(token_num)) if type(token_num) == list else token_num
            self.token_num_original = token_num

    def calculate_flops_ret_enc(self):
        D_in, D, D_mlp, flops = 1152, 1152, 4304, 0

        # 1. PATCH EMBED
        flops += self.token_nums[0] * D_in * D
        # 2. Layer
        for idx, T in enumerate(self.token_nums[1:-1]):
            flops += 4 * T * D * D + 2 * T * T * D
            flops += 2 * T * D * D_mlp

        return flops / 1e+9

    def calculate_flops_ret_dec(self):
        D, D_kv, D_mlp, D_lora, flops = 2048, 256, 16384, 32, 0

        # 1. LAYER
        for T in self.token_nums[1:-1]: # 28 Layer
            # SA : Q_proj
            flops += T * D * D + 2 * T * D_lora * D
            # SA : KV_proj
            flops += 2 * T * (D * D_kv + D * D_lora + D_lora * D_kv)
            # SA : proj
            flops += T * D * D + 2 * T * D_lora * D
            # SA : ATTN
            flops += T * T * D
            # MLP
            flops += 3 * T * (D * D_mlp + D * D_lora + D_lora * D_mlp)

        return flops / 1e+9

    def calculate_flops_qa_enc(self, K):
        D_in, D, D_out, flops = 1176, 1280, 3584, 0

        # 1. PATCH EMBED
        flops += self.token_nums[0] * D_in * D

        # 2. ENCODER Layer
        for idx, T in enumerate(self.token_nums[1:-1]):
            flops += 4 * T * D * D + 2 * T * T * D
            flops += 8 * T * D * D

        # 3. MERGER / QA
        flops += 4 * self.token_nums[-1] * (D * D + D * D_out)

        return K * flops / 1e+9

    def calculate_flops_qa_dec(self):
        D, D_kv, D_mlp, flops = 3584, 512, 18944, 0

        # 1. LAYER
        for T in self.token_nums[1:-1]: # 28 Layer
            flops += 2 * T * D * D + 2 * T * D * D_kv + 2 * T * T * D
            flops += 3 * (T * D * D_mlp)

        return flops / 1e+9


def dataGenerator(case, token_num, shape = None, device="cuda", dtype=torch.float32):

    if case == "QA_ENC":
        hidden_states = torch.rand((token_num, 1176), device=device, dtype=dtype)
        grid_thw = torch.tensor([[1, 114, 88]], device=device, dtype=torch.int32).expand(1, -1)
        data = [hidden_states, grid_thw]
    elif case == "QA_DEC":
        attention_mask = torch.ones((1, token_num), device=device, dtype=torch.bool)
        position_ids = torch.arange(0, token_num, device=device, dtype=torch.int32).repeat(3, 1)[:, None]
        input_embeds = torch.rand((1, token_num, 3584), device=device, dtype=dtype)
        cache_position = torch.arange(0, token_num, device=device, dtype=torch.int32)
        data = [None, attention_mask, position_ids, None, input_embeds, True, False, False, True, cache_position]
    elif case == "RET_ENC":
        pixel_values = torch.rand(shape, device=device, dtype=dtype)
        data = [pixel_values]
    elif case == "RET_DEC":
        attention_mask = torch.zeros((1, 1, token_num, token_num), device=device, dtype=dtype)
        position_ids = torch.arange(0, token_num, device=device, dtype=torch.int32)[None]
        input_embeds = torch.rand((1, token_num, 2048), device=device, dtype=dtype)
        cache_position = torch.arange(0, token_num, device=device, dtype=torch.int32)
        data = [None, attention_mask, position_ids, None, input_embeds, None, None, False, True, True, cache_position, 0]
    else:
        raise ValueError

    return data

@torch.no_grad()
def benchmark(
    model: torch.nn.Module,
    token_num:int = 1,
    runs: int = 40,
    throw_out: float = 0.25,
    verbose: bool = False,
    case:str = None,
    shape=None,
    device  = "cuda",
    dtype = torch.bfloat16,
) -> float:
    model = model.eval().to(device)
    warm_up = int(runs * throw_out)

    inputs = dataGenerator(case, token_num=token_num, shape=shape, device=device, dtype=dtype)

    total, times, peak_memories = 0, [], []
    for i in tqdm(range(runs), disable=not verbose, desc="Benchmarking"):
        if i == warm_up:
            start, total, times, peak_memories = time.time(), 0, [], []

        tracemalloc.start()
        start_gpt = time.perf_counter()
        with torch.cuda.amp.autocast(enabled=True, dtype=dtype):
            model(*inputs)
        end_gpt = time.perf_counter()
        total += 1

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times.append(end_gpt - start_gpt)
        peak_memories.append(peak / 1024)  # bytes -> KB

    avg_time = statistics.mean(times)
    std_time = statistics.stdev(times)
    avg_memory = statistics.mean(peak_memories)
    std_memory = statistics.stdev(peak_memories)

    end = time.time()
    elapsed = end - start
    throughput = total / elapsed
    if verbose:
        print(f"🔁 Benchmark over {int(runs * (1 - throw_out))} runs:")
        print(f"⏱️ Time:   {avg_time:.6f} sec (± {std_time:.6f})")
        print(f"📦 Memory: {avg_memory:.2f} KB (± {std_memory:.2f})")
        print(f"Throughput: {throughput:.2f} im/s")
        print()

    return throughput
