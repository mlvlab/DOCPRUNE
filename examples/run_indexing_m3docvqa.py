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

import faiss
import torch
from loguru import logger
from tqdm.auto import tqdm

from m3docrag.datasets.m3_docvqa.dataset import M3DocVQADataset
from m3docrag.utils.args import parse_args

from m3docrag.utils.paths import LOCAL_EMBEDDINGS_DIR


def main():
    args = parse_args()

    logger.info("Loading M3DocVQA")

    dataset = M3DocVQADataset(args)

    logger.info("Loading M3DocVQA -- all embeddings")

    docid2embs = dataset.load_all_embeddings()

    d = 128
    quantizer = faiss.IndexFlatIP(d)

    if args.faiss_index_type == "flatip":
        index = quantizer

    elif args.faiss_index_type == "ivfflat":
        ncentroids = 1024
        index = faiss.IndexIVFFlat(quantizer, d, ncentroids)
    else:
        nlist = 100
        m = 8
        index = faiss.IndexIVFPQ(quantizer, d, nlist, m, 8)

    logger.info("Flattening all PDF pages")

    all_token_embeddings = []

    for doc_id, doc_emb in tqdm(docid2embs.items(), total=len(docid2embs)):
        # e.g., doc_emb - torch.Size([9, 1030, 128])
        for page_id in range(len(doc_emb)):
            all_token_embeddings.append(doc_emb[page_id].view(-1, d))

    logger.info(len(all_token_embeddings))

    all_token_embeddings = torch.cat(all_token_embeddings, dim=0)
    all_token_embeddings = all_token_embeddings.float().numpy()
    logger.info(all_token_embeddings.shape)

    logger.info("Creating index")

    index.train(all_token_embeddings)
    index.add(all_token_embeddings)
    embedding_dir = Path(LOCAL_EMBEDDINGS_DIR) / args.embedding_name
    Path(embedding_dir).mkdir(exist_ok=True)
    index_output_path = str(embedding_dir / "index.bin")
    logger.info(f"Saving index at {index_output_path}")

    faiss.write_index(index, index_output_path)


if __name__ == "__main__":
    main()
