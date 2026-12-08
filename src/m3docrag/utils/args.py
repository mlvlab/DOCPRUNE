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

from dataclasses import dataclass, field
from typing import Optional
import transformers
from icecream import ic


@dataclass
class TrainingArguments(transformers.TrainingArguments):

    # Data settings
    split: str = 'train'
    data_name: str = field(default='m3-docvqa', metadata={"help": "Local name to be stored at LOCAL_DATA_DIR"})
    data_len: int = field(default=None, metadata={"help": "number of examples to subsample from dataset"})
    embedding_name: str = "colpali-v1.2_m3-docvqa_dev"

    # Retrieval settings
    loop_unique_doc_ids: bool = field(default=False, metadata={"help": "if true, apply retrieval only on unique doc ids"})

    n_retrieval_pages: int = 1
    per_device_eval_batch_size: int  = 1

    # Embedding indexing settings
    faiss_index_type: str = field(default='ivfflat', metadata={"choices": ['flatip', 'ivfflat', 'ivfpq']})

    # Local paths
    model_name_or_path: Optional[str] = field(default="Qwen2-VL-7B-Instruct")
    retrieval_model_name_or_path: Optional[str] = field(default="colpaligemma-3b-pt-448-base")
    retrieval_adapter_model_name_or_path: Optional[str] = field(default="colpali-v1.2")

    # Model settings
    bits: int = field(default=16, metadata={"help": "Floating point precision. Use '4' for 4-bit quantization to save memory"})

    # DocPrune (a stage is disabled when its threshold is not given)
    ret_tau_bg:  Optional[float] = field(default=None, metadata={"help": "BTP background-ratio threshold for the retriever (ColPali)"})
    qa_tau_bg:   Optional[float] = field(default=None, metadata={"help": "BTP background-ratio threshold for the VQA model (Qwen2-VL)"})
    qa_tau_qst:  Optional[float] = field(default=None, metadata={"help": "QTP question-relevance threshold"})
    qa_tau_comp: Optional[float] = field(default=None, metadata={"help": "CTP comprehension threshold (set together with qa_tau_att)"})
    qa_tau_att:  Optional[float] = field(default=None, metadata={"help": "CTP attention-importance threshold (set together with qa_tau_comp)"})
    tau_e:                 float = field(default=0.0, metadata={"help": "BTP pixel tolerance; 0 = a pixel is background only if it equals the background color"})
    grayscale_type:          int = field(default=0, metadata={"help": "BTP grayscale conversion: 0 = channel mean, 1 = luminance", "choices": [0, 1]})
    info_ret:               list = field(default=None, init=False)  # built from the options above
    info_qa:                list = field(default=None, init=False)
    version:         str = field(default="1.0.0", metadata={"help": "name of the summary file (<version>.pkl) in output_dir"})
    debug:          bool = field(default=False, metadata={"help": "run only the first few samples"})

    # DocPrune : MMLongbench
    client_use:   bool = False
    fix_size:     bool = False


def parse_args(args=None):
    parser = transformers.HfArgumentParser(TrainingArguments)
    parsed_args, remaining_args = parser.parse_args_into_dataclasses(args, return_remaining_strings=True)
    ic(remaining_args)

    # [BTP, QTP, CTP] per model; 0 disables a stage (see m3docrag.DocPrune.compression.resetInfo)
    a = parsed_args
    if (a.qa_tau_comp is None) != (a.qa_tau_att is None):
        raise ValueError("CTP needs both --qa_tau_comp and --qa_tau_att")
    btp = lambda tau_bg: 0 if tau_bg is None else [tau_bg, a.tau_e, a.grayscale_type]
    a.info_ret = [btp(a.ret_tau_bg), 0, 0]
    a.info_qa  = [btp(a.qa_tau_bg),
                  0 if a.qa_tau_qst is None else [a.qa_tau_qst],
                  0 if a.qa_tau_comp is None else [a.qa_tau_comp, a.qa_tau_att]]
    return parsed_args
