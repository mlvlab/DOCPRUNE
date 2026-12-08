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
from typing import Union

from m3docrag.vqa import qwen2


class VQAModel:
    """Qwen2-VL question answering model."""

    def __init__(self, model_name_or_path: Union[str, Path], **kwargs):
        model_loaded = qwen2.init(model_name_or_path=model_name_or_path, **kwargs)
        self.model = model_loaded['model']
        self.processor = model_loaded['processor']

        # greedy decoding
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

    def generate(self, images, question) -> str:
        responses = qwen2.generate(
            model=self.model,
            processor=self.processor,
            images=images,
            question=question,
        )
        return responses[0].strip()
