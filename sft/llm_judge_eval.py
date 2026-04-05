import argparse
import json
import os
import random
import re
import time
import traceback
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch

try:
    import torch_npu  # type: ignore

    torch_npu.npu.set_compile_mode(jit_compile=False)
    HAS_TORCH_NPU = True
except Exception:
    torch_npu = None
    HAS_TORCH_NPU = False


DEFAULT_SYSTEM_PROMPT = "你是一个熟悉外汇管理政策的专家，请用专业、准确且详细的语言回答问题。"
DEFAULT_JUDGE_TIMEOUT = 120
ALLOWED_WINNERS = {"base", "lora", "tie"}


@dataclass
class JudgeResult:
    accuracy_score: float
    completeness_score: float
    professionalism_score: float
    overall_score: float
    winner: str
    reason: str


class QwenInference:
    def __init__(
        self,
        base_model_name: str,
        device: torch.device,
        lora_model_path: Optional[str] = None,
    ) -> None:
        self.base_model_name = base_model_name
        self.lora_model_path = lora_model_path
        self.device = device

        self.tokenizer = None
        self.model = None

        self._load_model()

    def _load_model(self) -> None:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
            padding_side="left",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=torch.bfloat16,
            device_map=None,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        base_model.to(self.device)

        if self.lora_model_path:
            adapter_weight_path = os.path.join(self.lora_model_path, "adapter_model.safetensors")
            if not os.path.exists(adapter_weight_path):
                raise FileNotFoundError(
                    f"LoRA 目录缺少 adapter_model.safetensors: {adapter_weight_path}"
                )
            self.model = PeftModel.from_pretrained(
                base_model,
                self.lora_model_path,
                device_map=None,
                torch_dtype=torch.bfloat16,
            )
            self.model.to(self.device)
        else:
            self.model = base_model

        self.model.eval()

    def generate_response(
        self,
        question: str,
        top_p: float = 0.85,
        top_k: int = 50,
        temperature: float = 0.5,
        do_sample: bool = False,
        num_beams: int = 4,
        length_penalty: float = 1.2,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 3,
        min_new_tokens: int = 80,
        max_new_tokens: int = 1024,
    ) -> str:
        input_text = (
            f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        inputs = self.tokenizer(input_text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                top_p=top_p,
                top_k=top_k,
                temperature=temperature,
                do_sample=do_sample,
                num_beams=num_beams,
                length_penalty=length_penalty,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                min_new_tokens=min_new_tokens,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "<|im_start|>assistant\n" in full_response:
            response = full_response.split("<|im_start|>assistant\n")[-1]
            if "<|im_end|>" in response:
                response = response.split("<|im_end|>")[0]
        else:
            response = full_response
        return response.strip()


def load_eval_samples(eval_file: str) -> List[Dict[str, str]]:
    with open(eval_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("评测文件必须是 list[dict] 格式。")

    validated = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx} 条样本不是对象。")
        if "question" not in item or "answer" not in item:
            raise ValueError(f"第 {idx} 条样本缺少 question 或 answer 字段。")
        question = str(item["question"]).strip()
        answer = str(item["answer"]).strip()
        if not question or not answer:
            raise ValueError(f"第 {idx} 条样本的 question 或 answer 为空。")
        validated.append({"question": question, "answer": answer})

    return validated


def sample_eval_set(
    samples: List[Dict[str, str]],
    max_samples: int,
    shuffle: bool,
    seed: int,
) -> List[Dict[str, str]]:
    if shuffle:
        rnd = random.Random(seed)
        shuffled = samples[:]
        rnd.shuffle(shuffled)
    else:
        shuffled = samples
    return shuffled[:max_samples]


def build_judge_messages(
    question: str,
    reference_answer: str,
    base_answer: str,
    lora_answer: str,
) -> List[Dict[str, str]]:
    system_prompt = (
        "你是一个严格的中文问答评测专家，负责评估外贸/外汇政策问答质量。"
        "请根据参考答案，对候选回答A（base）和候选回答B（lora）进行评分。"
        "评分维度包括准确性、完整性、专业性，每项0到10分，总分0到10分。"
        "请只返回 JSON，不要输出任何额外解释。"
    )

    user_prompt = f"""
请对下面两个候选回答进行评估，并严格返回 JSON 对象。

问题：
{question}

参考答案：
{reference_answer}

候选回答A（base）：
{base_answer}

候选回答B（lora）：
{lora_answer}

返回 JSON，字段必须包含：
- accuracy_score: number，表示 B 相对参考答案的准确性得分，0-10
- completeness_score: number，表示 B 相对参考答案的完整性得分，0-10
- professionalism_score: number，表示 B 在政策问答场景中的专业性得分，0-10
- overall_score: number，表示 B 的综合得分，0-10
- winner: string，只能是 "base"、"lora"、"tie"
- reason: string，简要说明裁决原因

要求：
1. winner 表示 A 和 B 对比后的胜者。
2. 上述分数字段全部针对 B（即 lora 回答）本身打分。
3. 如果 A 和 B 都明显失效，可以返回 tie。
4. 只输出合法 JSON。
""".strip()
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("评委返回内容中未找到 JSON 对象。")
        return json.loads(match.group(0))


def normalize_score(value: Any, field_name: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 不是合法数字: {value}") from exc

    if score < 0 or score > 10:
        raise ValueError(f"{field_name} 超出 0-10 范围: {score}")
    return round(score, 2)


def validate_judge_result(payload: Dict[str, Any]) -> JudgeResult:
    missing_fields = [
        field
        for field in [
            "accuracy_score",
            "completeness_score",
            "professionalism_score",
            "overall_score",
            "winner",
            "reason",
        ]
        if field not in payload
    ]
    if missing_fields:
        raise ValueError(f"评委返回缺少字段: {missing_fields}")

    winner = str(payload["winner"]).strip().lower()
    if winner not in ALLOWED_WINNERS:
        raise ValueError(f"winner 非法: {winner}")

    reason = str(payload["reason"]).strip()
    if not reason:
        raise ValueError("reason 不能为空。")

    return JudgeResult(
        accuracy_score=normalize_score(payload["accuracy_score"], "accuracy_score"),
        completeness_score=normalize_score(payload["completeness_score"], "completeness_score"),
        professionalism_score=normalize_score(payload["professionalism_score"], "professionalism_score"),
        overall_score=normalize_score(payload["overall_score"], "overall_score"),
        winner=winner,
        reason=reason,
    )


def call_judge_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    timeout: int,
) -> JudgeResult:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }

    response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    body = response.json()

    choices = body.get("choices") or []
    if not choices:
        raise ValueError("评委 API 未返回 choices。")

    message = choices[0].get("message") or {}
    content = message.get("content")
    if not content:
        raise ValueError("评委 API 未返回 message.content。")

    parsed = extract_json_object(content)
    return validate_judge_result(parsed)


def build_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    success_records = [r for r in records if r["status"] == "success"]
    failed_records = [r for r in records if r["status"] != "success"]

    if success_records:
        avg_accuracy = round(
            sum(r["judge"]["accuracy_score"] for r in success_records) / len(success_records), 4
        )
        avg_completeness = round(
            sum(r["judge"]["completeness_score"] for r in success_records) / len(success_records), 4
        )
        avg_professionalism = round(
            sum(r["judge"]["professionalism_score"] for r in success_records) / len(success_records), 4
        )
        avg_overall = round(
            sum(r["judge"]["overall_score"] for r in success_records) / len(success_records), 4
        )
    else:
        avg_accuracy = 0.0
        avg_completeness = 0.0
        avg_professionalism = 0.0
        avg_overall = 0.0

    base_wins = sum(1 for r in success_records if r["judge"]["winner"] == "base")
    lora_wins = sum(1 for r in success_records if r["judge"]["winner"] == "lora")
    ties = sum(1 for r in success_records if r["judge"]["winner"] == "tie")
    judged_total = len(success_records)

    return {
        "total_samples": len(records),
        "judged_samples": judged_total,
        "failed_samples": len(failed_records),
        "average_scores": {
            "accuracy": avg_accuracy,
            "completeness": avg_completeness,
            "professionalism": avg_professionalism,
            "overall": avg_overall,
        },
        "winner_counts": {
            "base": base_wins,
            "lora": lora_wins,
            "tie": ties,
        },
        "winner_rates": {
            "base": round(base_wins / judged_total, 4) if judged_total else 0.0,
            "lora": round(lora_wins / judged_total, 4) if judged_total else 0.0,
            "tie": round(ties / judged_total, 4) if judged_total else 0.0,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge 自动评测脚本")
    parser.add_argument("--eval-file", type=str, required=True, help="评测集 JSON 文件")
    parser.add_argument("--base-model", type=str, required=True, help="基础模型名称或路径")
    parser.add_argument("--lora-model-path", type=str, required=True, help="LoRA adapter 目录")
    parser.add_argument("--judge-model", type=str, default=os.getenv("JUDGE_MODEL"), help="评委模型名")
    parser.add_argument(
        "--judge-base-url",
        type=str,
        default=os.getenv("OPENAI_BASE_URL"),
        help="OpenAI 兼容 API Base URL，例如 https://xxx/v1",
    )
    parser.add_argument(
        "--judge-api-key",
        type=str,
        default=os.getenv("OPENAI_API_KEY"),
        help="OpenAI 兼容 API Key",
    )
    parser.add_argument("--output-file", type=str, required=True, help="输出 JSON 报告路径")
    parser.add_argument("--max-samples", type=int, default=100, help="最多评测样本数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否随机抽样，默认开启",
    )
    parser.add_argument("--judge-timeout", type=int, default=DEFAULT_JUDGE_TIMEOUT, help="评委 API 超时时间（秒）")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.judge_model:
        raise ValueError("缺少评委模型名称，请通过 --judge-model 或 JUDGE_MODEL 提供。")
    if not args.judge_base_url:
        raise ValueError("缺少评委 API 地址，请通过 --judge-base-url 或 OPENAI_BASE_URL 提供。")
    if not args.judge_api_key:
        raise ValueError("缺少评委 API Key，请通过 --judge-api-key 或 OPENAI_API_KEY 提供。")
    if args.max_samples <= 0:
        raise ValueError("--max-samples 必须大于 0。")


def ensure_output_dir(output_file: str) -> None:
    parent_dir = os.path.dirname(os.path.abspath(output_file))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def main() -> None:
    args = parse_args()

    try:
        validate_args(args)
        ensure_output_dir(args.output_file)

        print("加载评测数据...")
        all_samples = load_eval_samples(args.eval_file)
        eval_samples = sample_eval_set(
            samples=all_samples,
            max_samples=min(args.max_samples, len(all_samples)),
            shuffle=args.shuffle,
            seed=args.seed,
        )
        print(f"评测样本数: {len(eval_samples)}")

        device = torch.device("npu:0" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu")
        print(f"使用设备: {device}")

        print("加载基础模型...")
        base_inference = QwenInference(
            base_model_name=args.base_model,
            device=device,
            lora_model_path=None,
        )

        print("加载 LoRA 模型...")
        lora_inference = QwenInference(
            base_model_name=args.base_model,
            device=device,
            lora_model_path=args.lora_model_path,
        )

        records: List[Dict[str, Any]] = []
        start_time = time.time()

        for idx, sample in enumerate(eval_samples, start=1):
            question = sample["question"]
            reference_answer = sample["answer"]
            print("=" * 80)
            print(f"[{idx}/{len(eval_samples)}] 评测问题: {question}")

            record: Dict[str, Any] = {
                "index": idx,
                "question": question,
                "reference_answer": reference_answer,
                "status": "success",
            }

            try:
                base_answer = base_inference.generate_response(question=question)
                lora_answer = lora_inference.generate_response(question=question)
                record["base_answer"] = base_answer
                record["lora_answer"] = lora_answer

                judge_messages = build_judge_messages(
                    question=question,
                    reference_answer=reference_answer,
                    base_answer=base_answer,
                    lora_answer=lora_answer,
                )
                judge_result = call_judge_api(
                    base_url=args.judge_base_url,
                    api_key=args.judge_api_key,
                    model=args.judge_model,
                    messages=judge_messages,
                    timeout=args.judge_timeout,
                )
                record["judge"] = asdict(judge_result)
                print(
                    f"winner={judge_result.winner}, "
                    f"overall={judge_result.overall_score}, "
                    f"accuracy={judge_result.accuracy_score}"
                )
            except Exception as exc:
                record["status"] = "failed"
                record["error"] = str(exc)
                record["traceback"] = traceback.format_exc()
                print(f"评测失败: {exc}")

            records.append(record)

        elapsed = round(time.time() - start_time, 2)
        summary = build_summary(records)

        report = {
            "config": {
                "eval_file": args.eval_file,
                "base_model": args.base_model,
                "lora_model_path": args.lora_model_path,
                "judge_model": args.judge_model,
                "judge_base_url": args.judge_base_url,
                "max_samples": args.max_samples,
                "shuffle": args.shuffle,
                "seed": args.seed,
                "device": str(device),
                "judge_timeout": args.judge_timeout,
                "has_torch_npu": HAS_TORCH_NPU,
            },
            "summary": summary,
            "elapsed_seconds": elapsed,
            "records": records,
        }

        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print("=" * 80)
        print("评测完成")
        print(f"报告已保存到: {args.output_file}")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    except Exception as exc:
        print(f"脚本执行失败: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
