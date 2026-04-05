import time
import torch
import torch_npu

from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-14B"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

print(f"模型设备映射:{model.hf_device_map}")

prompt = "帮我详细的介绍一下大语言模型。"
messages = [{"role": "user", "content": prompt}]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)

device = next(model.parameters()).device
model_inputs = tokenizer([text], return_tensors="pt").to(device)

start_time = time.time()
with torch.no_grad():
    generated_ids = model.generate(
        **model_inputs,
        top_p=0.85,
        top_k=50,
        temperature=0.4,
        do_sample=True,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        min_new_tokens=200,
        max_new_tokens=32768,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
end_time = time.time()
print(f"推理时间: {end_time - start_time:.2f}秒")

output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

try:
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

if index != 0:
    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    print(f"思考内容: {thinking_content}")

content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
print(f"生成内容: {content}")
