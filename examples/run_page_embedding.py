# Copyright 2024 Bloomberg Finance L.P.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import accelerate
import safetensors
import torch
import transformers
from accelerate import Accelerator
from loguru import logger
from tqdm import tqdm

from m3docrag.datasets.m3_docvqa import M3DocVQADataset
from m3docrag.retrieval import ColPaliRetrievalModel
from m3docrag.utils.args import parse_args
from m3docrag.utils.distributed import (
    barrier,
    global_rank,
    is_distributed,
    local_rank,
    log_runtime_info,
    print_gpu_stats,
)
from m3docrag.utils.paths import (
    LOCAL_DATA_DIR,
    LOCAL_MODEL_DIR, LOCAL_EMBEDDINGS_DIR,
)

from m3docrag.DocPrune.compression import resetInfo
from m3docrag.DocPrune.profiling_utils import benchmark

from m3docrag.DocPrune.utils import resultManager

logger.info(torch.__version__)
logger.info(transformers.__version__)
logger.info(accelerate.__version__)


def main():
    args = parse_args()

    log_runtime_info()
    print_gpu_stats()

    accelerator = Accelerator()

    if not is_distributed() or global_rank() == 0:
        logger.info(f"Process {global_rank()}:{local_rank()} - args {args}")

    if is_distributed():
        barrier()

    local_data_dir = Path(LOCAL_DATA_DIR) / args.data_name
    local_retrieval_model_dir = (
        Path(LOCAL_MODEL_DIR) / args.retrieval_model_name_or_path
    )
    local_retrieval_adapter_model_dir = (
        Path(LOCAL_MODEL_DIR) / args.retrieval_adapter_model_name_or_path
    )

    # Download datasets / model checkpoints
    if not is_distributed() or global_rank() == 0:
        if not local_data_dir.exists():
            raise ValueError(f"Data directory {local_data_dir} does not exist")

        if not local_retrieval_model_dir.exists():
            raise ValueError(
                f"Retrieval model directory {local_retrieval_model_dir} does not exist"
            )

        if not local_retrieval_adapter_model_dir.exists():
            raise ValueError(
                f"Retrieval adapter model directory {local_retrieval_adapter_model_dir} does not exist"
            )

    if is_distributed():
        barrier()

    retrieval_model = ColPaliRetrievalModel(
        backbone_name_or_path=local_retrieval_model_dir,
        adapter_name_or_path=local_retrieval_adapter_model_dir,
    )

    dataset = M3DocVQADataset(args=args)

    def collate_fn(examples):
        return {k: [ex[k] for ex in examples] for k in ["doc_id", "images"]}

    data_loader = torch.utils.data.DataLoader(
        dataset=dataset,
        collate_fn=collate_fn,
        batch_size=1,
        shuffle=False,
        batch_sampler=None,
        sampler=None,
        drop_last=False,
        num_workers=args.dataloader_num_workers,
    )

    retrieval_model.model, data_loader = accelerator.prepare(
        retrieval_model.model, data_loader
    )

    save_dir = Path(LOCAL_EMBEDDINGS_DIR) / args.embedding_name
    save_dir.mkdir(exist_ok=True, parents=True)
    logger.info(f"Results will be saved at: {save_dir}")
    info_ret = retrieval_model.model.model.info
    resetInfo(info_ret, args.info_ret)

    logs = {"drop_ratio_enc": [], "drop_ratio_dec": [], "flop_enc": [], "flop_dec": []}
    for i, datum in enumerate(tqdm(data_loader)):
        if args.debug and i == 5:
            break

        doc_id = datum["doc_id"][0]
        logger.info(doc_id)

        doc_embs, log = retrieval_model.encode_images(
            images=datum["images"][0],
            batch_size=args.per_device_eval_batch_size,
            to_cpu=True,
            use_tqdm=False,
        )

        # [n_pages, n_tokens, emb_dim]
        doc_embs = torch.stack(doc_embs, dim=0)

        # Store embedding as BF16 by default
        doc_embs = doc_embs.to(torch.bfloat16)

        logger.info(doc_embs.shape)
        for k, v in log.items():
            logger.info(f" : {k} : {v.mean():.1f} : {v.round(decimals= 2)}")
            logs[k].append(v)

        # Save the embedding
        safetensors.torch.save_file({"embeddings": doc_embs}, save_dir / f"{doc_id}.safetensors")

    logger.info(
        f"Process {global_rank()}:{local_rank()} Results correctly saved at {save_dir}"
    )

    log_stats = {"save_dir": save_dir, "version": args.version, "info_ret": args.info_ret, "per_device_eval_batch_size" : args.per_device_eval_batch_size,
                 "model_ret" : args.retrieval_model_name_or_path}
    info_ret["profile_enc"].benchmark_mode(), info_ret["profile_dec"].benchmark_mode()
    log_stats["drop_ratio_ret_enc"] = torch.cat(logs["drop_ratio_enc"], dim=-1).mean().item()
    log_stats["drop_ratio_ret_dec"] = torch.cat(logs["drop_ratio_dec"], dim=-1).mean().item()
    log_stats["flop_ret_enc"] = torch.cat(logs["flop_enc"], dim=-1).mean().item()
    log_stats["flop_ret_dec"] = torch.cat(logs["flop_dec"], dim=-1).mean().item()
    log_stats["layer_drop_tokens_ret_enc"] = info_ret['profile_enc'].layer_drop_tokens
    log_stats["layer_drop_tokens_ret_dec"] = info_ret['profile_dec'].layer_drop_tokens
    log_stats["thr_ret_enc"] = benchmark(retrieval_model.model.model.vision_tower,   token_num=info_ret["profile_enc"].get_token_num_input(), shape=(1, 3, 448, 448), case="RET_ENC" , runs=40, throw_out=0.25)
    log_stats["thr_ret_dec"] = benchmark(retrieval_model.model.model.language_model, token_num=info_ret["profile_dec"].get_token_num_input(), case="RET_DEC", runs=40, throw_out=0.25)

    resultManager(file_name=f"{args.version}_ret.pkl", folder_path=args.output_dir, new_result=log_stats)

    if is_distributed():
        barrier()


if __name__ == "__main__":
    main()
