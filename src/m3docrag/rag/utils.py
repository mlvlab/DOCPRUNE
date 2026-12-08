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


def get_top_k_pages(docid2scores: dict, k: int):
    """
    # Example usage:
    # doc_id -> (page scores, per-page token similarities)
    docid2scores = {
        "doc1": ([10, 50, 30], [s10, s11, s12]),
        "doc2": ([40, 20, 60], [s20, s21, s22]),
        "doc3": ([70, 90], [s30, s31]),
    }

    k = 3
    top_k_pages = get_top_k_pages(docid2scores, k)
    print(top_k_pages)

    -> [('doc3', 1, 90, s31), ('doc3', 0, 70, s30), ('doc2', 2, 60, s22)]
    """
    # Flatten the dictionary into a list of tuples (doc_id, page_index, score)
    flattened_scores = [
        (doc_id, page_index, score, sim)
        for doc_id, scores in docid2scores.items()
        for page_index, (score, sim) in enumerate(zip(scores[0], scores[1]))
    ]

    # Sort by score in descending order
    flattened_scores.sort(key=lambda x: x[2], reverse=True)

    # Get the top-k entries
    top_k_pages = flattened_scores[:k]

    return top_k_pages
