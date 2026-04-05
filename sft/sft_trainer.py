import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HCCL_EXEC_TIMEOUT'] = '3600'
os.environ['HCCL_CONNECT_TIMEOUT'] = '3600'

import sys
import importlib
import inspect
import json
import torch
import logging
import argparse
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from torch.utils.data import DataLoader

try:
    import torch_npu

    NPU_AVAILABLE = True
    print("昇腾NPU支持已启用")
except Exception:
    NPU_AVAILABLE = False
    print("昇腾NPU不支持")

try:
    from accelerate import init_empty_weights as _acc_init_empty_weights
except Exception:
    _acc_init_empty_weights = None

if _acc_init_empty_weights is not None:
    try:
        if "transformers.modeling_utils" in sys.modules:
            sys.modules["transformers.modeling_utils"].init_empty_weights = _acc_init_empty_weights
        else:
            try:
                _mu = importlib.import_module("transformers.modeling_utils")
                setattr(_mu, "init_empty_weights", _acc_init_empty_weights)
            except ModuleNotFoundError:
                pass
    except Exception:
        pass


def _fallback_find_tied_parameters(model):
    groups = {}
    for name, p in model.named_parameters():
        try:
            key = p.data_ptr()
        except Exception:
            key = id(p)
        groups.setdefault(key, []).append(name)
    tied = {}
    for key, names in groups.items():
        if len(names) > 1:
            for n in names:
                tied[n] = [x for x in names if x != n]
    return tied


try:
    if "transformers.modeling_utils" in sys.modules:
        _mu = sys.modules["transformers.modeling_utils"]
    else:
        _mu = importlib.import_module("transformers.modeling_utils")
    if not hasattr(_mu, "find_tied_parameters"):
        setattr(_mu, "find_tied_parameters", _fallback_find_tied_parameters)
except Exception as e:
    print(f"import出错:{e}")
    raise

try:
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, TaskType
except ImportError as e:
    print(f"import出错:{e}")
    raise

# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     handlers=[
#         logging.FileHandler(r'sft_trainer.log', mode='w', encoding='utf-8'),
#         logging.StreamHandler()
#     ]
# )
logger = logging.getLogger(__name__)

TOKENIZER = None
DATA_CONFIG = None


def preprocess_function(examples):
    inputs = []
    labels = []

    q_list = examples.get('question') or []
    a_list = examples.get('answer') or []

    for question, answer in zip(q_list, a_list):
        input_text = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        answer_text = f"{answer}<|im_end|>"

        input_tokens = TOKENIZER.encode(input_text, add_special_tokens=False)
        answer_tokens = TOKENIZER.encode(answer_text, add_special_tokens=False)

        combined = input_tokens + answer_tokens
        max_len = DATA_CONFIG.max_seq_length

        if len(combined) > max_len:
            keep_input_len = len(input_tokens)
            keep_answer_len = max_len - keep_input_len
            if keep_answer_len <= 0:
                combined = combined[:max_len]
                input_len = max_len
            else:
                combined = input_tokens + answer_tokens[:keep_answer_len]
                input_len = keep_input_len
        else:
            input_len = len(input_tokens)

        lab = [-100] * input_len + combined[input_len:]
        if len(lab) != len(combined):
            lab = lab[:len(combined)]

        inputs.append(combined)
        labels.append(lab)

    pad_id = TOKENIZER.pad_token_id or TOKENIZER.eos_token_id
    max_batch_len = max(len(x) for x in inputs) if len(inputs) > 0 else 0
    batch_input_ids = []
    batch_labels = []
    for inp, lab in zip(inputs, labels):
        pad_len = max_batch_len - len(inp)
        batch_input_ids.append(inp + [pad_id] * pad_len)
        batch_labels.append(lab + [-100] * pad_len)

    return {"input_ids": batch_input_ids, "labels": batch_labels}


@dataclass
class ModelConfig:
    model_name: str = None
    tokenizer_name: Optional[str] = None
    cache_dir: str = None
    use_flash_attention: bool = None
    torch_dtype: str = None


@dataclass
class LoRAConfig:
    r: int = None
    lora_alpha: int = None
    target_modules: List[str] = None
    lora_dropout: float = None
    bias: str = None
    task_type: str = None


@dataclass
class TrainingConfig:
    output_dir: str = None
    num_train_epochs: int = None
    per_device_train_batch_size: int = None
    per_device_eval_batch_size: int = None
    gradient_accumulation_steps: int = None
    learning_rate: float = None
    weight_decay: float = None
    lr_scheduler_type: str = None
    warmup_ratio: float = None
    logging_steps: int = None
    save_steps: int = None
    eval_steps: int = None
    evaluation_strategy: str = None
    save_total_limit: int = None
    load_best_model_at_end: bool = None
    metric_for_best_model: str = None
    greater_is_better: bool = None
    report_to: str = None
    run_name: str = None
    dataloader_num_workers: int = None
    fp16: bool = None
    bf16: bool = None
    gradient_checkpointing: bool = None
    max_grad_norm: float = None


@dataclass
class DataConfig:
    train_file: str = None
    validation_split: float = None
    max_seq_length: int = None
    ignore_pad_token_for_loss: bool = None


class PolicySFTTrainer:
    def __init__(self,
                 model_config: ModelConfig,
                 lora_config: LoRAConfig,
                 training_config: TrainingConfig,
                 data_config: DataConfig):
        self.model_config = model_config
        self.lora_config = lora_config
        self.training_config = training_config
        self.data_config = data_config

        self.device_info = self.get_device_info()
        self.is_main_process = self._detect_main_process()
        if self.is_main_process:
            logger.info(f"检测到设备:{self.device_info}")

        self.tokenizer = None
        self.model = None
        self.trainer = None

    def _detect_main_process(self) -> bool:
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
        return local_rank == 0

    def get_device_info(self):
        if NPU_AVAILABLE and getattr(torch, "npu", None) and torch.npu.is_available():
            device_count = torch.npu.device_count()
            device_name = torch.npu.get_device_name(0)
            return {'type': 'npu', 'count': device_count, 'name': device_name}
        elif torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            return {'type': 'cuda', 'count': device_count, 'name': device_name}
        else:
            return {'type': 'cpu', 'count': 1, 'name': 'CPU'}

    def setup_model_and_tokenizer(self):
        if self.is_main_process:
            logger.info(f"加载模型:{self.model_config.model_name}")

        torch_dtype = getattr(torch, self.model_config.torch_dtype, torch.bfloat16)

        tokenizer_name = self.model_config.tokenizer_name or self.model_config.model_name
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            cache_dir=self.model_config.cache_dir,
            trust_remote_code=True,
            padding_side="right",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs = {
            "cache_dir": self.model_config.cache_dir,
            "torch_dtype": torch_dtype,
            "trust_remote_code": True,
        }

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_config.model_name,
            **model_kwargs,
            low_cpu_mem_usage=True,
        )

        if self.training_config.gradient_checkpointing:
            try:
                if hasattr(self.model, "gradient_checkpointing_enable"):
                    self.model.gradient_checkpointing_enable()
                if hasattr(self.model.config, "use_cache"):
                    self.model.config.use_cache = False
            except Exception as e:
                if self.is_main_process:
                    logger.warning(f"设置 gradient_checkpointing/use_cache 失败: {e}")

        self.setup_lora()

        if self.is_main_process:
            logger.info("模型和分词器设置完成")

    def _detect_target_modules(self):
        candidate_names = set()
        for name, module in self.model.named_modules():
            for key in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                        "c_attn", "c_proj", "qkv_proj", "query_key_value", "attn", "qkv", "wq", "wv", "w1", "w2"]:
                if key in name:
                    candidate_names.add(key)
        if candidate_names:
            if self.is_main_process:
                logger.info("检测到的attention/proj关键名: %s", sorted(list(candidate_names)))
            return list(candidate_names)
        return self.lora_config.target_modules

    def setup_lora(self):
        if self.is_main_process:
            logger.info("设置LoRA配置")
        # auto_targets = self._detect_target_modules()
        # chosen_targets = auto_targets or self.lora_config.target_modules
        chosen_targets = self.lora_config.target_modules

        peft_config = LoraConfig(
            r=self.lora_config.r,
            lora_alpha=self.lora_config.lora_alpha,
            target_modules=chosen_targets,
            lora_dropout=self.lora_config.lora_dropout,
            bias=self.lora_config.bias,
            task_type=TaskType.CAUSAL_LM
        )

        self.model = get_peft_model(self.model, peft_config)

        lora_found = False
        for name, p in self.model.named_parameters():
            if "lora" in name or "adapter" in name or "delta" in name:
                p.requires_grad = True
                lora_found = True
            else:
                p.requires_grad = False

        if not lora_found:
            for name, p in self.model.named_parameters():
                if "peft" in name or "lora" in name:
                    p.requires_grad = True
                    lora_found = True

        trainable = [(n, p.numel()) for n, p in self.model.named_parameters() if p.requires_grad]
        if sum(cnt for _, cnt in trainable) == 0:
            if self.is_main_process:
                logger.warning("PEFT未检测到可训练LoRA参数——将启用模型中最后若干Linear层作为回退以便调试。")
            linear_modules = []
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    linear_modules.append((name, module))
            if len(linear_modules) > 0:
                K = min(20, len(linear_modules))
                for name, module in linear_modules[-K:]:
                    for pn, p in module.named_parameters():
                        try:
                            p.requires_grad = True
                        except Exception:
                            pass
                if self.is_main_process:
                    logger.info("已将最后%d个 Linear 模块标记为可训练（示例: %s）", K, [n for n, _ in linear_modules[-K:]])
            else:
                if self.is_main_process:
                    logger.error("未发现 Linear 模块，作为最后回退将所有参数设为可训练（资源消耗大）")
                for name, p in self.model.named_parameters():
                    p.requires_grad = True

        # if self.is_main_process:
        #     trainable_info = [(n, p.requires_grad, p.numel()) for n, p in self.model.named_parameters()]
        #     for item in trainable_info:
        #         logger.info(item)

    def load_and_prepare_data(self) -> Dict[str, Dataset]:
        if self.is_main_process:
            logger.info(f"加载训练数据: {self.data_config.train_file}")

        with open(self.data_config.train_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, list):
            dataset = Dataset.from_list(data)
        else:
            dataset = Dataset.from_dict(data)

        global TOKENIZER, DATA_CONFIG
        TOKENIZER = self.tokenizer
        DATA_CONFIG = self.data_config

        processed_dataset = dataset.map(
            preprocess_function,
            batched=True,
            remove_columns=dataset.column_names
        )

        if self.data_config.validation_split > 0:
            split_dataset = processed_dataset.train_test_split(test_size=self.data_config.validation_split, seed=42)
            train_dataset = split_dataset['train']
            eval_dataset = split_dataset['test']
        else:
            train_dataset = processed_dataset
            eval_dataset = None

        if self.is_main_process:
            logger.info(f"训练集大小: {len(train_dataset)}")
            if eval_dataset:
                logger.info(f"验证集大小: {len(eval_dataset)}")

        return {'train': train_dataset, 'eval': eval_dataset}

    def _build_causal_collator(self):
        tokenizer = self.tokenizer
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

        def collator(features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
            max_len = max(len(f["input_ids"]) for f in features)
            input_ids = []
            labels = []
            for f in features:
                ids = f["input_ids"] + [pad_id] * (max_len - len(f["input_ids"]))
                lab = f["labels"] + [-100] * (max_len - len(f["labels"]))
                input_ids.append(ids)
                labels.append(lab)
            input_ids = torch.tensor(input_ids, dtype=torch.long)
            labels = torch.tensor(labels, dtype=torch.long)
            attention_mask = (input_ids != pad_id).long()
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

        return collator

    def setup_trainer(self, datasets: Dict[str, Dataset]):
        if self.is_main_process:
            logger.info("设置Trainer")

        has_eval_dataset = datasets['eval'] is not None and len(datasets['eval']) > 0
        load_best_model = self.training_config.load_best_model_at_end and has_eval_dataset

        if has_eval_dataset:
            evaluation_strategy = self.training_config.evaluation_strategy
        else:
            evaluation_strategy = "no"
            load_best_model = False

        candidate_kwargs = dict(
            output_dir=self.training_config.output_dir,
            num_train_epochs=self.training_config.num_train_epochs,
            per_device_train_batch_size=self.training_config.per_device_train_batch_size,
            per_device_eval_batch_size=self.training_config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            lr_scheduler_type=self.training_config.lr_scheduler_type,
            warmup_ratio=self.training_config.warmup_ratio,
            logging_steps=self.training_config.logging_steps,
            save_steps=self.training_config.save_steps,
            eval_steps=self.training_config.eval_steps,
            eval_strategy=evaluation_strategy,
            save_strategy="steps",
            save_total_limit=self.training_config.save_total_limit,
            load_best_model_at_end=load_best_model,
            metric_for_best_model=self.training_config.metric_for_best_model,
            greater_is_better=self.training_config.greater_is_better,
            report_to=(None if self.training_config.report_to in ["none", "None", None] else self.training_config.report_to),
            run_name=self.training_config.run_name,
            dataloader_num_workers=self.training_config.dataloader_num_workers,
            fp16=self.training_config.fp16,
            bf16=self.training_config.bf16,
            gradient_checkpointing=self.training_config.gradient_checkpointing,
            max_grad_norm=self.training_config.max_grad_norm,
            remove_unused_columns=False,
        )

        try:
            sig = inspect.signature(TrainingArguments.__init__)
            accepted_params = set(sig.parameters.keys())
            accepted_params.discard('self')
            filtered_kwargs = {k: v for k, v in candidate_kwargs.items() if k in accepted_params}
        except Exception:
            filtered_kwargs = candidate_kwargs

        training_args = TrainingArguments(**filtered_kwargs)
        data_collator = self._build_causal_collator()

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=datasets['train'],
            eval_dataset=datasets['eval'],
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )

    def _get_torch_device(self):
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
        if NPU_AVAILABLE and getattr(torch, "npu", None) and torch.npu.is_available():
            return torch.device(f"npu:{local_rank}")
        elif torch.cuda.is_available():
            return torch.device(f"cuda:{local_rank}")
        else:
            return torch.device("cpu")

    def _sanity_check_one_step(self):
        if not self.is_main_process:
            return

        logger.info("执行训练前 sanity-check（主进程单步前向 + loss.requires_grad 检查）...")
        if self.trainer is None:
            logger.warning("trainer 未初始化，跳过 sanity check")
            return

        tmp_loader = DataLoader(self.trainer.train_dataset, batch_size=1, collate_fn=self.trainer.data_collator)
        batch = next(iter(tmp_loader))

        try:
            logger.info("BATCH keys: %s", list(batch.keys()))
            if isinstance(batch.get("labels"), torch.Tensor):
                labels0 = batch["labels"][0][:200].tolist()
                logger.info("labels[0][:200] 示例: %s", labels0)
                unique_vals = set(labels0)
                logger.info("labels[0][:200] unique sample values: %s", sorted(list(unique_vals))[:20])
        except Exception as e:
            logger.warning("打印 batch 信息时出错: %s", e)

        device = self._get_torch_device()
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        try:
            self.model.to(device)
        except Exception:
            pass

        self.model.train()
        with torch.set_grad_enabled(True):
            outputs = self.model(**batch)
            loss = getattr(outputs, "loss", None)
            if loss is None and isinstance(outputs, (tuple, list)) and len(outputs) > 0:
                loss = outputs[0]

        logger.info("sanity-check: loss type=%s", type(loss))
        if isinstance(loss, torch.Tensor):
            logger.info("sanity-check: loss.requires_grad=%s, device=%s, dtype=%s", loss.requires_grad, loss.device, loss.dtype)
            if not loss.requires_grad:
                trainable = [(n, p.requires_grad, p.numel()) for n, p in self.model.named_parameters()][:400]
                logger.error("sanity-check 失败：loss.requires_grad=False。下列为前400个参数 (name, requires_grad, numel):")
                for item in trainable:
                    logger.error(item)
                raise RuntimeError(
                    "loss.requires_grad=False —— 通常表示 labels 全被 -100 mask 或 loss 未与可训练参数连通。请检查上面的 labels 输出与 LoRA 可训练参数。")
        else:
            logger.error("sanity-check 失败：loss 不是 torch.Tensor（或为 None），可能模型未计算 loss（labels 未正确传入或全部被 mask）。")
            raise RuntimeError("模型未返回 tensor loss（labels 可能缺失或被全部 mask），请检查 data preprocessing 与 collator。")

    def train(self):
        """
           执行 SFT 监督微调训练的主方法

           功能流程（类似 Spring 的 Bean 装配 + 训练执行）:
               1. 记录训练开始日志（主进程）
               2. setup_model_and_tokenizer() -> 类似 @PostConstruct 初始化模型和分词器
               3. load_and_prepare_data() -> 类似 DAO 层加载数据并预处理
               4. setup_trainer() -> 类似配置 Trainer 容器
               5. （可选）sanity-check -> 类似单元测试的冒烟测试
               6. trainer.train() -> 执行实际训练（类似调用 Service 层业务逻辑）
               7. 返回训练结果

           设计模式:
               - 模板方法模式：固定训练流程，具体细节由子方法实现
               - 单例模式：只有主进程（rank=0）记录关键日志，避免重复输出

           返回值:
               train_result: transformers.Trainer 的训练结果对象
                   包含全局步数、训练损失、训练时长等指标

           异常处理:
               - 由上层 main() 函数统一捕获并记录日志
               - 类似 Java 的 throws Exception，这里直接抛出运行时异常
           """
        # 【步骤 1】主进程日志记录（类似 Java 的 Logger.info()）
        # 只有主进程（LOCAL_RANK=0）会输出日志，避免多卡训练时重复打印
        if self.is_main_process:
            logger.info("开始 SFT 训练")

        # 【步骤 2】初始化模型和分词器（类似 Java 的依赖注入）
        # 内部完成：
        #   - 加载预训练模型权重（Qwen3-8B）
        #   - 初始化 tokenizer（分词器）
        #   - 应用 LoRA 适配器（参数高效微调）
        #   - 启用 gradient_checkpointing（节省显存）
        self.setup_model_and_tokenizer()

        # 【步骤 3】加载并预处理训练数据（类似 JDBC 读取数据 + 数据清洗）
        # 内部完成：
        #   - 从 JSON 文件读取训练数据
        #   - 划分训练集/验证集（根据 validation_split）
        #   - 对每条数据进行 tokenize 编码
        #   - 构建 input_ids 和 labels（loss 计算用）
        datasets = self.load_and_prepare_data()

        # 【步骤 4】配置 Trainer（类似 Spring 配置 TrainingArguments Bean）
        # 内部完成：
        #   - 设置训练超参数（学习率、batch_size、epoch 等）
        #   - 配置优化器（AdamW + learning rate schedule）
        #   - 准备数据 collator（batch 拼接时的 padding 策略）
        #   - 初始化 accelerate 分布式训练环境（支持 NPU/CUDA）
        self.setup_trainer(datasets)

        # 【步骤 5】（可选）冒烟测试（类似 JUnit 的@Test 前置检查）
        # 当前已注释掉，用于调试时验证：
        #   - labels 是否正确（是否有 -100 mask）
        #   - loss 是否能正确计算梯度（requires_grad=True）
        #   - LoRA 参数是否正确标记为可训练
        # self._sanity_check_one_step()

        # 【步骤 6】执行训练（类似调用 service.train() 业务方法）
        # 内部完成：
        #   - 多轮 epoch 迭代
        #   - 前向传播 + 反向传播 + 参数更新
        #   - 定期保存 checkpoint（save_steps）
        #   - 定期记录日志（logging_steps）
        #   - 定期评估（eval_steps，如果有验证集）
        train_result = self.trainer.train()

        # 【步骤 7】（已注释）保存训练结果（类似写入 JSON 报告）
        # 当前代码已注释，原本功能是：
        #   - 将 train_result 序列化为 JSON
        #   - 保存到 output_dir/train_results.json
        #   - 包含训练损失、步数、时长等指标

        # 【返回值】训练结果对象（类似 Java 的 ResultDTO）
        return train_result

    def evaluate(self):
        if self.trainer is None:
            logger.error("训练器未初始化，请先运行train()方法")
            return None
        if self.is_main_process:
            logger.info("开始评估")
        eval_result = self.trainer.evaluate()
        if self.is_main_process:
            with open(os.path.join(self.training_config.output_dir, "eval_results.json"), "w") as f:
                json.dump(eval_result, f, indent=2)
            logger.info("评估完成（主进程）")
        return eval_result


def load_config_from_file(config_file: str) -> Dict[str, Any]:
    with open(config_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def create_configs_from_dict(config_dict: Dict[str, Any]) -> tuple:
    model_config = ModelConfig(**config_dict.get('model', {}))
    lora_config = LoRAConfig(**config_dict.get('lora', {}))
    training_config = TrainingConfig(**config_dict.get('training', {}))
    data_config = DataConfig(**config_dict.get('data', {}))
    return model_config, lora_config, training_config, data_config


def main():
    """
    SFT 微调训练的主入口函数

    功能流程:
        1. 解析命令行参数（配置文件路径、评估模式开关）
        2. 加载并解析 JSON 配置文件
        3. 创建模型、LoRA、训练、数据四大模块配置
        4. 初始化 PolicySFTTrainer 训练器
        5. 根据模式执行训练或纯评估

    支持两种运行模式:
        - 训练模式 (默认): 完整训练流程，保存最优模型
        - 评估模式 (eval_only): 仅对已有模型进行评估，不更新权重
    """
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="SFT training (Qwen SFT with LoRA) config")

    # 必需参数：配置文件路径
    # 用法示例：python sft_trainer.py --config ./config.json
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")

    # 可选标志：仅评估模式
    # 用法示例：python sft_trainer.py --config ./config.json --eval_only
    # 作用：加载已有模型和检查点，只执行验证集评估，不训练
    parser.add_argument("--eval_only", action="store_true", help="仅进行评估")

    # 解析命令行参数
    args = parser.parse_args()

    # 从 JSON 配置文件加载配置字典
    # 返回格式：{"model": {...}, "lora": {...}, "training": {...}, "data": {...}}
    config_dict = load_config_from_file(args.config)

    # 将配置字典拆分为四个独立的配置对象
    # 类似 Java 的 Config 类拆分：ModelConfig, LoRAConfig, TrainingConfig, DataConfig
    model_config, lora_config, training_config, data_config = create_configs_from_dict(config_dict)

    # 创建 SFT 训练器实例
    # 类似 Spring 的 Bean 初始化，注入所有配置依赖
    trainer = PolicySFTTrainer(
        model_config=model_config,  # 模型配置（Qwen3-8B、精度等）
        lora_config=lora_config,  # LoRA 配置（秩、目标模块等）
        training_config=training_config,  # 训练超参数（学习率、batch size 等）
        data_config=data_config  # 数据配置（数据路径、序列长度等）
    )

    try:
        # 判断运行模式
        if args.eval_only:
            # ========== 纯评估模式 ==========
            # 步骤 1: 初始化模型和分词器（加载已有权重）
            trainer.setup_model_and_tokenizer()

            # 步骤 2: 加载并预处理数据集（划分验证集）
            datasets = trainer.load_and_prepare_data()

            # 步骤 3: 配置训练器（准备评估环境）
            trainer.setup_trainer(datasets)

            # 步骤 4: 在验证集上执行评估
            # 输出指标：eval_loss, perplexity 等
            trainer.evaluate()
        else:
            # ========== 完整训练模式 ==========
            # 一键式训练流程（内部自动完成所有初始化和训练步骤）
            # 包括：加载模型 -> 准备数据 -> 训练 -> 评估 -> 保存检查点
            trainer.train()

    except Exception as e:
        # 捕获训练过程中的所有异常
        # 记录错误日志并重新抛出，便于调试
        logger.error(f"训练过程中出现错误：{e}")
        raise


if __name__ == "__main__":
    main()
