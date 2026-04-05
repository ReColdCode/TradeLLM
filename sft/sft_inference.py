import time
import argparse
import traceback

import torch

try:
    import torch_npu

    torch_npu.npu.set_compile_mode(jit_compile=False)
    HAS_TORCH_NPU = True
except Exception:
    torch_npu = None
    HAS_TORCH_NPU = False

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


class ModelInference:
    def __init__(self, base_model_name: str, lora_model_path: str, device):
        self.base_model_name = base_model_name
        self.lora_model_path = lora_model_path
        self.device = device

        self.tokenizer = None
        self.model = None

        self.load_model()

    def load_model(self):
        print(f"加载基础模型: {self.base_model_name}")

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

        try:
            print(f"移动基础模型到设备{self.device}")
            base_model.to(self.device)
        except Exception as e:
            print(f"将基础模型移动到{self.device} 时出错: {e}")
            raise

        self.model = PeftModel.from_pretrained(
            base_model,
            self.lora_model_path,
            device_map=None,
            torch_dtype=torch.bfloat16
        )

        try:
            print(f"移动LoRA模型到设备{self.device}")
            self.model.to(self.device)
        except Exception as e:
            print(f"将PeftModel移动到{self.device}时出错: {e}")
            raise

        self._count_para()

    def _count_para(self):
        base_params = {}
        lora_params = {}
        total_base_params = 0
        total_lora_params = 0

        for name, param in self.model.named_parameters():
            dev = str(param.device)

            if any(lora_keyword in name for lora_keyword in ['lora_', 'lora.', 'lora_A', 'lora_B']):
                lora_params.setdefault(dev, 0)
                lora_params[dev] += param.numel()
                total_lora_params += param.numel()
            else:
                base_params.setdefault(dev, 0)
                base_params[dev] += param.numel()
                total_base_params += param.numel()

        print("=====模型参数按设备统计=====")
        print(f"基础模型参数总数: {total_base_params}")
        print(f"LoRA参数总数: {total_lora_params}")

    def generate_response(self,
                          question: str,
                          top_p: float = 0.85,
                          top_k: float = 50,
                          temperature: float = 0.5,
                          do_sample: bool = False,
                          num_beams: int = 4,
                          length_penalty: float = 1.2,
                          repetition_penalty: float = 1.15,
                          no_repeat_ngram_size: int = 3,
                          min_new_tokens: int = 200,
                          max_new_tokens: int = 65536,
                          ) -> str:
        """
        question: 输入问题
        max_new_tokens: 最大生成token数
        temperature: 温度参数
        top_p: top_p采样参数
        do_sample: 是否采样
        """
        system_prompt = "你是一个熟悉外汇管理政策的专家，请用专业、准确且详细的语言回答问题。"
        input_text = (f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                      f"<|im_start|>user\n{question}<|im_end|>"
                      f"\n<|im_start|>assistant\n"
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


def main():
    parser = argparse.ArgumentParser(description="SFT(LoRA) 单卡推理(npu:0)")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-14B", help="基础模型名称")
    parser.add_argument("--model_path", type=str, required=True, help="LoRA模型目录")
    parser.add_argument("--question", type=str, required=True, help="输入问题")

    args = parser.parse_args()

    device = torch.device("npu:0" if torch.npu.is_available() else "cpu")

    try:
        inference = ModelInference(
            base_model_name=args.base_model,
            lora_model_path=args.model_path,
            device=device
        )
    except Exception:
        print("模型初始化失败:")
        traceback.print_exc()
        return

    print("=" * 50)
    print(f"问题: {args.question}")

    try:
        start_time = time.time()
        response = inference.generate_response(question=args.question)
        end_time = time.time()

        print("=" * 50)
        print("回答:")
        print(response)

        print("=" * 50)
        print(f"回答用时: {end_time - start_time:.2f} 秒")
    except Exception:
        print(f"生成回答时出错:")
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()
