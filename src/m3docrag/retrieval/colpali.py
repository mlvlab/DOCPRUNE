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

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
from typing import List

from colpali_engine.models import ColPali, ColPaliProcessor

from m3docrag.DocPrune.compression import resetInfo


def init(
    backbone_name_or_path="/job/model/colpaligemma-3b-pt-448-base",
    adapter_name_or_path= "/job/model/colpali-v1.2",
    dtype=torch.bfloat16,
):
    """
    Load ColPali Model and Processor from (locally downloaded) HF checkpoint.
    
    Args:
        - backbone_model_name_or_path: downloaded from https://huggingface.co/vidore/colpaligemma-3b-pt-448-base
        - adapter_name_or_path: downloaded from https://huggingface.co/vidore/colpali-v1.2
    Return:
        - model
        - processor
    """

    model = ColPali.from_pretrained(
        backbone_name_or_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).eval()

    model.load_adapter(adapter_name_or_path)
    processor = ColPaliProcessor.from_pretrained(adapter_name_or_path, use_fast=True)

    return model, processor


def encode_images(
    model,
    processor,
    images: List[Image.Image],
    batch_size: int = 4,
    to_cpu: bool = False,
    use_tqdm: bool = False,
    collate_fn=None,
    ):
    """Create document embeddings with ColPali

    Args:
        model
        processor
        images (List[Image.Image])
            (n_pages)
        batch_size (int, optional):
            batch size. Defaults to 4.
        to_cpu (bool, optional):
            whether to save embeddings in cpu tensors. Defaults to False.
        use_tqdm (bool, optional):
            whether to show tqdm progress bar. Defaults to False.
        collate_fn (_type_, optional):
            custom collate_fn for document dataloader. Defaults to None.

    Returns:
        doc_embs: List[torch.tensor]
            visual embedding of documents (n_pages, n_tokens, n_dimension)
        logs: Dict[str, torch.tensor]
            drop ratio and FLOPs of the encoder / decoder for each batch
    """    

    if collate_fn is None:
        collate_fn = processor.process_images

    # run inference - docs
    dataloader = DataLoader(
        images,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    doc_embs = []
    if use_tqdm:
        dataloader = tqdm(dataloader)

    info_ret = model.model.info
    resetInfo(info_ret)
    drop_ratio_encs, drop_ratio_decs, flop_encs, flop_decs = [], [], [], []
    for batch_doc in dataloader:
        with torch.no_grad():
            batch_doc = {k: v.to(model.device) for k, v in batch_doc.items()}
            embeddings_doc = model(**batch_doc)
            if to_cpu:
                embeddings_doc = embeddings_doc.to("cpu")
        embeddings_doc = torch.stack(list(torch.unbind(embeddings_doc))) # (1, 1030, 128)
        if model.model.info["source"] is not None:
            mask = model.model.info["source"][None, :, None].to(device=embeddings_doc.device)
            embeddings_doc = embeddings_doc.masked_fill(mask == 0, 0)
        doc_embs.extend(embeddings_doc)

        flop_encs.append(info_ret["profile_enc"].calculate_flops_ret_enc())
        flop_decs.append(info_ret["profile_dec"].calculate_flops_ret_dec())
        drop_ratio_encs.append(info_ret["profile_enc"].get_drop_ratio())
        drop_ratio_decs.append(info_ret["profile_dec"].get_drop_ratio())

    return doc_embs, {"drop_ratio_enc" : torch.tensor(drop_ratio_encs), "drop_ratio_dec" : torch.tensor(drop_ratio_decs), "flop_enc" : torch.tensor(flop_encs), "flop_dec" : torch.tensor(flop_decs)}


def encode_queries(
    model,
    processor,
    queries: List[str],
    batch_size: int = 4,
    to_cpu: bool = False,
    use_tqdm: bool = False,
    collate_fn=None,
    ):
    """Create query embeddings with ColPali

    Args:
        model
        processor
        queries (List[str]):
            text queries (n_queries,)
        batch_size (int, optional):
            batch size. Defaults to 4.
        to_cpu (bool, optional):
            whether to save embeddings in cpu tensors. Defaults to False.
        use_tqdm (bool, optional):
            whether to show tqdm progress bar. Defaults to False.
        collate_fn (_type_, optional):
            custom collate_fn for document dataloader. Defaults to None.
    Returns:
        query_embs: List[torch.tensor]
            embedding of queries (n_queries, n_tokens, n_dimension)
    """    

    if collate_fn is None:
        collate_fn = processor.process_queries

    # run inference - queries
    dataloader = DataLoader(
        queries,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    query_embs = []
    if use_tqdm:
        dataloader = tqdm(dataloader)
    for batch_query in dataloader:
        with torch.no_grad():
            batch_query = {k: v.to(model.device) for k, v in batch_query.items()}
            embeddings_query = model(**batch_query)
            if to_cpu:
                embeddings_query = embeddings_query.to("cpu")
        query_embs.extend(list(torch.unbind(embeddings_query)))
    return query_embs


def retrieve(model, processor, query, doc_embeds):
    """Score every page of a document against the query

    Returns:
        scores: MaxSim score of each page (1, n_pages)
        sim: similarity of each image token to the query, averaged over query tokens (n_pages, 1024)
    """
    info_ret = model.model.info
    info_ret["profile_enc"].activate = info_ret["profile_dec"].activate = False
    query_embeds = encode_queries(model, processor, queries=[query], batch_size=1)
    info_ret["profile_enc"].activate = info_ret["profile_dec"].activate = True

    qs = torch.stack(query_embeds).to(dtype=torch.float32, device="cuda")
    ds = doc_embeds.to(dtype=torch.float32, device="cuda")

    scores = processor.score_multi_vector(qs, ds) # (1, 23)
    sim = (ds @ qs.permute(0, 2, 1))[:, :-6, ].mean(dim=-1) # (23, 1024)
    return scores, sim


class ColPaliRetrievalModel:

    def __init__(self, 
        backbone_name_or_path="/job/model/colpaligemma-3b-pt-448-base",
        adapter_name_or_path= "/job/model/colpali-v1.2",
        dtype=torch.bfloat16,
    ):
        model, processor = init(backbone_name_or_path=backbone_name_or_path,
                                adapter_name_or_path=adapter_name_or_path,
                                dtype=dtype,
        )
        self.model = model.eval()
        self.processor = processor

    def encode_queries(self,
        queries: List[str],
        batch_size: int = 4,
        to_cpu: bool = False,
        use_tqdm: bool = False,
        collate_fn=None
    ):
        return encode_queries(
            model=self.model,
            processor=self.processor,
            queries=queries,
            batch_size=batch_size,
            to_cpu=to_cpu,
            use_tqdm=use_tqdm,
            collate_fn=collate_fn)

    def encode_images(self,
        images: List[Image.Image],
        batch_size: int = 4,
        to_cpu: bool = False,
        use_tqdm: bool = False,
        collate_fn=None,
    ):
        return encode_images(
            model=self.model,
            processor=self.processor,
            images=images,
            batch_size=batch_size,
            to_cpu=to_cpu,
            use_tqdm=use_tqdm,
            collate_fn=collate_fn,
        )

    def retrieve(self, query, doc_embeds):
        return retrieve(model=self.model, processor=self.processor, query=query, doc_embeds=doc_embeds)
