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


from typing import List, Dict, Tuple
from tqdm.auto import tqdm
import torch
import numpy as np

from .utils import get_top_k_pages


class RAGModelBase:
    """Page retrieval shared by RAG pipelines. Subclasses set `self.retrieval_model`."""

    def retrieve_pages_from_docs(
        self,
        query: str,
        docid2embs: Dict[str, torch.Tensor],
        
        index = None,
        token2pageuid = None,
        all_token_embeddings = None,

        n_return_pages: int = 1,
        show_progress=False,
    ) -> List[Tuple]:
        """
        Given text query and pre-extracted document embedding,
        calculate similarity scores and return top-n pages

        Args:
            - query (str): a text query to call retrieval model  
            - docid2embs (Dict[str, tensor]): collection of document embeddings
                key: document_id
                value: torch.tensor of size (n_tokens, emb_dim)
            - index: faiss index. If None, scores are computed exactly over docid2embs
            - token2pageuid: page uid of each token in the index
            - all_token_embeddings: list of per-page token embeddings (1030, 128), in index order
            - n_return_pages (int): number of pages to return

        Return:
            retrieval_results
            [(doc_id, page_idx, score, similarity of each page token to the query)...]
        """


        if index is not None:

            # [n_query_tokens, dim]
            query_embs = self.retrieval_model.encode_queries([query])[0]
            query_embs_np = query_embs.cpu().float().numpy().astype(np.float32) # (28, 128)

            # NN search
            k = n_return_pages
            D, I = index.search(query_embs_np, k) # (28, 3)

            # Sum the MaxSim scores across all query tokens for each document
            final_page2scores = {}
            pageuid2token = {}
            # Iterate over query tokens
            for q_idx, query_emb in enumerate(query_embs_np): # (28, 128)

                # Initialize a dictionary to hold document relevance scores
                curent_q_page2scores = {}

                for nn_idx in range(k):
                    found_nearest_doc_token_idx = I[q_idx, nn_idx]
                    page_uid = token2pageuid[found_nearest_doc_token_idx]
                    doc_idx, page_idx = found_nearest_doc_token_idx // 1030, found_nearest_doc_token_idx % 1030
                    pageuid2token[page_uid] = doc_idx
                    doc_token_emb = all_token_embeddings[doc_idx][page_idx].float().numpy()  # (128)
                    score = (query_emb * doc_token_emb).sum()

                    # MaxSim: aggregate the highest similarity score for each query token per document
                    if page_uid not in curent_q_page2scores:
                        curent_q_page2scores[page_uid] = score
                    else:
                        curent_q_page2scores[page_uid] = max(curent_q_page2scores[page_uid], score)

            
                for page_uid, score in curent_q_page2scores.items():
                    if page_uid in final_page2scores:
                        final_page2scores[page_uid] += score
                    else:
                        final_page2scores[page_uid] = score
                    
            # Sort documents by their final relevance score
            sorted_pages = sorted(final_page2scores.items(), key=lambda x: x[1], reverse=True)

            # Get the top-k document candidates
            top_k_pages = sorted_pages[:k]

            
            # [(doc_id, page_idx, scores)...]
            sorted_results = []
            for page_uid, score in top_k_pages:
                doc_idx = pageuid2token[page_uid]
                query_embs, doc_embs = query_embs.to(dtype=torch.float32), all_token_embeddings[doc_idx].to(device=query_embs.device, dtype=torch.float32)
                doc_sim = (query_embs @ doc_embs.T).mean(dim=0)[:-6]

                doc_id = page_uid.split('_page')[0]
                page_idx = int(page_uid.split('_page')[-1])
                sorted_results.append((doc_id, page_idx, score.item(), doc_sim))

            return sorted_results

        docid2scores = {}
        for doc_id, doc_embs in tqdm(docid2embs.items(), total=len(docid2embs), disable = not show_progress, desc="Calculating similarity score over documents"):
            scores, sim = self.retrieval_model.retrieve(query=query, doc_embeds=doc_embs)
            scores = scores.flatten().tolist()
            docid2scores[doc_id] = [scores, sim]

        # find the pages with top scores
        return get_top_k_pages(docid2scores=docid2scores, k=n_return_pages)
