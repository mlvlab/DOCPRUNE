# DocPrune: Efficient Document Question Answering via Background, Question, and Comprehension-aware Token Pruning

Official implementation of **DocPrune** (CVPR 2026). [[arXiv]](https://arxiv.org/abs/2604.22281)

Joonmyung Choi, Sanghyeok Lee, Jongha Kim, Sehyung Kim, Dohwan Ko, Jihyung Kil, Hyunwoo J. Kim

## Summary
### 1. DocPrune Pipeline
![DocPrune Pipeline](./assets/DocPrune_pipeline.png)

### 2. DocPrune Method (BTP, QTP, CTP)
![DocPrune Method](./assets/DocPrune_method.png)

## Setup
### 1. Requirements
The environment follows [M3DocRAG](https://github.com/bloomberg/m3docrag) (Python >= 3.10, CUDA for `flash-attn`).
Install PyTorch and `flash-attn` first (`flash-attn` needs PyTorch at build time), then this repository, then the patched `transformers` shipped in `./transformers`, which replaces the PyPI build:
```bash
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install packaging wheel ninja psutil
pip install flash-attn --no-build-isolation
pip install -e .                # DocPrune (package name: m3docrag)
pip install -e ./transformers   # patched transformers 4.47.1
conda install -y poppler        # for pdf2image (or: apt-get install poppler-utils)
```
`./transformers` is a modified copy of [Hugging Face Transformers](https://github.com/huggingface/transformers) v4.47.1 (Apache-2.0).
DocPrune hooks are added to `qwen2_vl` (modeling, image processing), `paligemma`, `siglip`, `gemma` and `generation/utils.py`.

### 2. Datasets
- **M3DocVQA**: follow the [M3DocVQA README](https://github.com/bloomberg/m3docrag/blob/main/m3docvqa/README.md) and place the data under `./m3docvqa/m3-docvqa/`.
- **MMLongBench-Doc** (optional): clone [MMLongBench-Doc](https://github.com/mayubo2333/MMLongBench-Doc) to `./MMLongBench-Doc/` so that `data/samples.json` and the PDFs in `data/documents/` exist, or set `LOCAL_MMLONGBENCH_DIR`.

### 3. Download model checkpoints
By default, we use ColPali-v1.2 for retrieval and Qwen2-VL-7B-Instruct for question answering.
```bash
git clone https://huggingface.co/vidore/colpaligemma-3b-pt-448-base  # ColPali backbone
git clone https://huggingface.co/vidore/colpali-v1.2                 # ColPali adapter
git clone https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct           # VQA
```

※ Place them under: `./weights/`

### Project Structure
All paths are relative to the repository root (override with `LOCAL_DATA_DIR`, `LOCAL_EMBEDDINGS_DIR`, `LOCAL_MODEL_DIR`, `LOCAL_MMLONGBENCH_DIR`, e.g. in a `.env` file).
```
DocPrune/
├── m3docvqa/
│   └── m3-docvqa/                     # Dataset (downloaded)
│       ├── embedding/                 # Saved page embeddings
│       │   ├── colpali-v1.2_dev_000/
│       │   └── ...
│       ├── multimodalqa/
│       ├── splits/
│       └── ...
├── MMLongBench-Doc/                   # (optional) MMLongBench-Doc
│   └── data/{samples.json, documents/}
├── weights/                           # Downloaded model checkpoints
│   ├── colpaligemma-3b-pt-448-base/
│   ├── colpali-v1.2/
│   └── Qwen2-VL-7B-Instruct/
└── outputs/                           # RAG results
```


## DocPrune Hyper-parameters
Each threshold is a separate option. A stage is disabled when its threshold is not given, and DocPrune is off when none is given.

| Option | Stage | Applied to | Meaning |
|---|---|---|---|
| `--ret_tau_bg` | BTP | Retriever (ColPali) | Background-ratio threshold τ<sub>bg</sub> |
| `--qa_tau_bg` | BTP | VQA model (Qwen2-VL) | Background-ratio threshold τ<sub>bg</sub> |
| `--qa_tau_qst` | QTP | VQA model | Question-relevance threshold τ<sub>q</sub> |
| `--qa_tau_comp` | CTP | VQA model | Comprehension threshold τ<sub>info</sub> (set with `--qa_tau_att`) |
| `--qa_tau_att` | CTP | VQA model | Attention-importance threshold τ<sub>att</sub> (set with `--qa_tau_comp`) |
| `--tau_e` | BTP | both | Pixel tolerance τ<sub>e</sub> (default `0`: a pixel is background only if it equals the background color) |
| `--grayscale_type` | BTP | both | `0` = channel mean (default), `1` = luminance |

Settings used in the paper for M3DocVQA (Appendix, Table B). The examples below use the 1-page setting.

| Pages (`N_PAGES`) | `--ret_tau_bg` | `--qa_tau_bg` | `--qa_tau_qst` | `--qa_tau_comp` | `--qa_tau_att` |
|---|---|---|---|---|---|
| 1 | 0.9 | 0.9 | 0.3 | 65 | 0.5 |
| 2 | 1.0 | 1.0 | 0.3 | 60 | 0.25 |
| 4 | 1.0 | 0.8 | 0.4 | 45 | 0.075 |

`--ret_tau_bg` is used when the embeddings are extracted (step 1), so a different value needs its own `EMBEDDING_NAME`.

## Example usage
Run the commands from the repository root.

### 1. Extract PDF embeddings
```bash
OUTPUT_DIR="./outputs"
EMBEDDING_NAME="colpali-v1.2_dev_000"

python examples/run_page_embedding.py --split=dev --loop_unique_doc_ids=True \
    --retrieval_model_name_or_path=colpaligemma-3b-pt-448-base --retrieval_adapter_model_name_or_path=colpali-v1.2 --data_name=m3-docvqa \
    --output_dir=$OUTPUT_DIR \
    --embedding_name=$EMBEDDING_NAME \
    --ret_tau_bg=0.9
```

### 2. Indexing
```bash
python examples/run_indexing_m3docvqa.py --data_name=m3-docvqa --split=dev --loop_unique_doc_ids=False \
    --output_dir=$OUTPUT_DIR \
    --embedding_name=$EMBEDDING_NAME \
    --faiss_index_type=ivfflat
```

### 3. RAG (M3DocVQA)
```bash
N_PAGES=1

python examples/run_rag_m3docvqa.py --split=dev --bits=16 --model_name_or_path=Qwen2-VL-7B-Instruct \
    --retrieval_model_name_or_path=colpaligemma-3b-pt-448-base --retrieval_adapter_model_name_or_path=colpali-v1.2 --data_name=m3-docvqa \
    --embedding_name=$EMBEDDING_NAME \
    --n_retrieval_pages=$N_PAGES \
    --output_dir=$OUTPUT_DIR \
    --qa_tau_bg=0.9 --qa_tau_qst=0.3 --qa_tau_comp=65 --qa_tau_att=0.5
```

### 4. RAG (MMLongBench-Doc)
Pages are embedded on the fly, so no embedding/indexing step is needed.
`--client_use=True` extracts the final answer with GPT-4o as in MMLongBench-Doc (`pip install -e ".[mmlongbench]"` and set `OPENAI_API_KEY`).
```bash
python examples/run_rag_mmlongbench.py --bits=16 --model_name_or_path=Qwen2-VL-7B-Instruct \
    --retrieval_model_name_or_path=colpaligemma-3b-pt-448-base --retrieval_adapter_model_name_or_path=colpali-v1.2 \
    --n_retrieval_pages=4 --fix_size=True --client_use=True \
    --output_dir=./outputs_mm \
    --qa_tau_bg=0.95 --qa_tau_comp=50 --qa_tau_att=0.3
```

## Citation
```bibtex
@inproceedings{choi2026docprune,
  title     = {DocPrune: Efficient Document Question Answering via Background, Question, and Comprehension-aware Token Pruning},
  author    = {Choi, Joonmyung and Lee, Sanghyeok and Kim, Jongha and Kim, Sehyung and Ko, Dohwan and Kil, Jihyung and Kim, Hyunwoo J.},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## Acknowledgements
This code builds on [M3DocRAG](https://github.com/bloomberg/m3docrag) (Apache-2.0); files taken from it keep their original license headers, and several were modified for DocPrune.
The answer scoring, answer-extraction prompt and page rendering in `src/m3docrag/datasets/mmlongbench/` are adapted from [MMLongBench-Doc](https://github.com/mayubo2333/MMLongBench-Doc) (Apache-2.0).
