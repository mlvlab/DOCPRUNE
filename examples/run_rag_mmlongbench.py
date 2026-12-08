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

from m3docrag.retrieval import ColPaliRetrievalModel
from m3docrag.rag import MultimodalRAGModel
from m3docrag.utils.args import parse_args
from accelerate import Accelerator
from loguru import logger
from pathlib import Path
from PIL import Image
import transformers
import accelerate
import datetime
import torch
import pytz
import json


from m3docrag.utils.distributed import (
    barrier,
    global_rank,
    is_distributed,
    local_rank,
    log_runtime_info,
    print_gpu_stats,
    supports_flash_attention,
)
from m3docrag.utils.paths import (
    LOCAL_MMLONGBENCH_DIR,
    LOCAL_MODEL_DIR,
)
from m3docrag.datasets.mmlongbench.eval.eval_score import eval_score, eval_acc_and_f1, make_results
from m3docrag.datasets.mmlongbench.utils import extract_images
from m3docrag.datasets.mmlongbench.eval.extract_answer import extract_answer
from m3docrag.datasets.mmlongbench import eval as mmlongbench_eval
from m3docrag.utils.prompts import short_answer_template
from m3docrag.vqa import VQAModel

from m3docrag.DocPrune.profiling_utils import benchmark
from m3docrag.DocPrune.compression import resetInfo
from m3docrag.DocPrune.utils import resultManager


def main():
    args = parse_args()

    logger.info(torch.__version__)
    logger.info(transformers.__version__)
    logger.info(accelerate.__version__)

    log_runtime_info()
    print_gpu_stats()

    accelerator = Accelerator()
    if not is_distributed() or global_rank() == 0:
        logger.info(f"Process {global_rank()}:{local_rank()} - args {args}")

    local_model_dir = Path(LOCAL_MODEL_DIR) / args.model_name_or_path
    local_retrieval_model_dir = (
            Path(LOCAL_MODEL_DIR) / args.retrieval_model_name_or_path
    )
    local_retrieval_adapter_model_dir = (
            Path(LOCAL_MODEL_DIR) / args.retrieval_adapter_model_name_or_path
    )

    if is_distributed():
        barrier()

    if not is_distributed() or global_rank() == 0:
        if not local_model_dir.exists():
            raise ValueError(
                f"Model directory {local_model_dir} does not exist"
            )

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

    # Create Retrieval Model (Step 1)
    retrieval_model = ColPaliRetrievalModel(
        backbone_name_or_path=local_retrieval_model_dir,
        adapter_name_or_path=local_retrieval_adapter_model_dir,
    )

    logger.info(f"loaded Retrieval model -: {local_retrieval_model_dir}")

    # Create QA / VQA Model (Step 2)
    vqa_model = VQAModel(
        model_name_or_path=local_model_dir,
        bits=args.bits,
        attn_implementation="flash_attention_2" if supports_flash_attention() else "eager",
        fix_size=args.fix_size,
    )
    logger.info(f"loaded VQA model: {local_model_dir}")

    rag_model = MultimodalRAGModel(retrieval_model=retrieval_model, vqa_model=vqa_model)

    logger.info("Created RAG model")
    mmlongbench_dir = Path(LOCAL_MMLONGBENCH_DIR)
    with open(mmlongbench_dir / "data" / "samples.json", 'r') as f:
        samples = json.load(f)
    with open(Path(mmlongbench_eval.__file__).parent / "prompt_for_answer_extraction.md") as f:
        prompt = f.read()
    logger.info("loaded dataset")

    retrieval_model.model, vqa_model.model = accelerator.prepare(
        retrieval_model.model, vqa_model.model
    )

    info_ret, info_qa = rag_model.retrieval_model.model.model.info, rag_model.vqa_model.model.visual.info
    resetInfo(info_ret, args.info_ret)
    resetInfo(info_qa,  args.info_qa)

    qid2result_qa, q_len, qid2result_ret, scores_qa = {}, len(samples), {"drop_ratio_enc" : [], "drop_ratio_dec" : [], "flop_enc" : [], "flop_dec" : [], "recall_at_k" : []}, []
    for idx, sample in enumerate(samples):
        if args.debug and idx == 15:
            break
        out_dict = {}
        doc_id, question, answer, answer_ret = sample["doc_id"], sample["question"], sample["answer"], set(eval(sample["evidence_pages"]))
        image_list = extract_images(sample, document_path=mmlongbench_dir / "data" / "documents", max_pages=120, resolution=144)

        images = [Image.open(path).convert("RGB") for path in image_list]
        doc_embs, logs = retrieval_model.encode_images(images=images, batch_size=1, to_cpu=False, use_tqdm=False)
        doc2embs = {doc_id : torch.stack(doc_embs)}
        top_n_page_retrieval_results = rag_model.retrieve_pages_from_docs(query=question, docid2embs=doc2embs, n_return_pages=args.n_retrieval_pages)
        images_new, doc_sims, pred_ret = [], [], []
        for doc_id, page_idx, match_score, doc_sim in top_n_page_retrieval_results:
            page_image = images[page_idx]
            images_new += [page_image]
            pred_ret += [page_idx + 1]  # 1-based page number, like evidence_pages
            doc_sims.append(doc_sim)
        answer_len = len(set(answer_ret)) if len(set(answer_ret)) else 1
        recall_at_k, info_qa["doc_sims"] = len(set(pred_ret).intersection(answer_ret)) / answer_len, doc_sims

        text_input = short_answer_template.substitute({"question": question})
        pred_qa = rag_model.run_vqa(images=images_new, question=text_input)
        if args.client_use:
            extracted_res = extract_answer(question, pred_qa, prompt)
            pred_ans = extracted_res.split("Answer format:")[0].split("Extracted answer:")[1].strip()
        else:
            extracted_res = pred_ans = pred_qa
        sample["extracted_res"], sample["response"] = extracted_res, pred_qa

        score = eval_score(answer, pred_ans, sample["answer_format"])
        sample["pred"], sample["score"] = pred_ans, score
        scores_qa.append(score)
        out_dict["answer"], out_dict["pred_qa"], out_dict["pred_answer"], out_dict["score"], out_dict["extracted_res"]  = answer, pred_qa, pred_ans, score, extracted_res
        out_dict["drop_ratio_enc"] = info_qa["profile_enc"].get_drop_ratio()
        out_dict["drop_ratio_dec"] = info_qa["profile_dec"].get_drop_ratio()
        out_dict["flop_enc"] = info_qa["profile_enc"].calculate_flops_qa_enc(args.n_retrieval_pages)
        out_dict["flop_dec"] = info_qa["profile_dec"].calculate_flops_qa_dec()


        logger.info("******************************************* RET *******************************************")
        logger.info(f"({idx}/{q_len}) recall_at_k | pred | answer : {recall_at_k} | {pred_ret} | {answer_ret}")
        for k, v in logs.items():
            logger.info(f"({idx}/{q_len}) {k} : {v.mean():.1f}")
            qid2result_ret[k].append(v)
        qid2result_ret["recall_at_k"].append(recall_at_k)
        logger.info("******************************************* QA  *******************************************")
        logger.info(f"({idx}/{q_len}) query : {question}")
        logger.info(f"({idx}/{q_len}) pred | answer : {pred_ans} | {answer}")
        logger.info(f"({idx}/{q_len}) score : {score} ({sum(scores_qa) / len(scores_qa)}, {sum(scores_qa)}/{len(scores_qa)})")

        logger.info(f"({idx}/{q_len}) drop_ratio enc/dec : {out_dict['drop_ratio_enc']:.1f}/{out_dict['drop_ratio_dec']:.1f}")
        logger.info(f"({idx}/{q_len}) flop       enc/dec : {out_dict['flop_enc']:.1f}/{out_dict['flop_dec']:.1f}")
        qid2result_qa[f"{idx}"] = out_dict

    acc, f1 = eval_acc_and_f1(samples)
    logger.info(f"Avg acc: {acc}")
    logger.info(f"Avg f1: {f1}")

    results = make_results(samples, logger=logger)

    save_dir = Path(args.output_dir)
    save_dir.mkdir(exist_ok=True, parents=True)

    EST = pytz.timezone("US/Eastern")
    experiment_date = (datetime.datetime.now().astimezone(EST).strftime("%Y-%m-%d_%H-%M-%S"))
    ret_name = args.retrieval_adapter_model_name_or_path
    pred_save_fname = f"{ret_name}_{args.faiss_index_type}_ret{args.n_retrieval_pages}_{args.model_name_or_path}_{experiment_date}.json"
    results_file = save_dir / pred_save_fname
    with open(results_file, "w") as f:
        json.dump(qid2result_qa, f, indent=4)

    log_stats = {"client_use" : args.client_use, "experiment_date": experiment_date, "path": pred_save_fname, "version": args.version, "fix_size" : args.fix_size, "model_name" : args.model_name_or_path,
                 "info_qa": args.info_qa, "info_ret": args.info_ret, "n_page": args.n_retrieval_pages, "f1": f1, "acc": acc, "transformer" : transformers.__version__}

    log_stats["recall_at_k"] = sum(qid2result_ret["recall_at_k"]) / len(qid2result_ret["recall_at_k"])
    info_ret["profile_enc"].benchmark_mode(), info_ret["profile_dec"].benchmark_mode(), info_qa["profile_enc"].benchmark_mode(), info_qa["profile_dec"].benchmark_mode()
    log_stats["drop_ratio_ret_enc"], log_stats["drop_ratio_ret_dec"] = torch.cat(qid2result_ret["drop_ratio_enc"], dim=-1).mean().item(), torch.cat(qid2result_ret["drop_ratio_dec"], dim=-1).mean().item()
    log_stats["flop_ret_enc"] = torch.cat(qid2result_ret["flop_enc"], dim=-1).mean().item()
    log_stats["flop_ret_dec"] = torch.cat(qid2result_ret["flop_dec"], dim=-1).mean().item()
    log_stats["thr_ret_enc"] = benchmark(retrieval_model.model.model.vision_tower,   token_num=info_ret["profile_enc"].get_token_num_input(), case="RET_ENC", shape=(1, 3, 448, 448), runs=40, throw_out=0.25)
    log_stats["thr_ret_dec"] = benchmark(retrieval_model.model.model.language_model, token_num=info_ret["profile_dec"].get_token_num_input(), case="RET_DEC", runs=40, throw_out=0.25)

    log_stats["drop_ratio_qa_enc"], log_stats["drop_ratio_qa_dec"] = sum([v["drop_ratio_enc"] for v in qid2result_qa.values()]) / len(qid2result_qa), sum([v["drop_ratio_dec"] for v in qid2result_qa.values()]) / len(qid2result_qa)
    log_stats["flop_qa_enc"] = sum([v["flop_enc"] for v in qid2result_qa.values()]) / len(qid2result_qa)
    log_stats["flop_qa_dec"] = sum([v["flop_dec"] for v in qid2result_qa.values()]) / len(qid2result_qa)

    log_stats["thr_qa_enc"]  = benchmark(rag_model.vqa_model.model.visual, token_num=info_qa["profile_enc"].get_token_num_input(), case="QA_ENC", runs=40, throw_out=0.25)
    log_stats["thr_qa_dec"]  = benchmark(rag_model.vqa_model.model.model,  token_num=info_qa["profile_dec"].get_token_num_input(), case="QA_DEC", runs=40, throw_out=0.25)
    log_stats["layer_drop_tokens_qa_enc"] = info_qa['profile_enc'].layer_drop_tokens
    log_stats["layer_drop_tokens_qa_dec"] = info_qa['profile_dec'].layer_drop_tokens

    log_stats.update(results)
    resultManager(file_name=f"{args.version}.pkl", folder_path=args.output_dir, new_result=log_stats)


if __name__ == "__main__":
    main()
