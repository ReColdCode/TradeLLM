# 启动训练
accelerate launch sft_trainer.py --config config.json

# 同步wandb
wandb sync offline-run-dddddddd_dddddd-xxxxxxxx

# 启动推理
python sft_inference.py \
    --model_path /home/jovyan/sft_package/lora \
    --question "请详细说明境内专用外汇账户的收入和支出范围。列出主要政策依据、适用对象、收入与支出的具体项目，并举例说明。输出格式请分条列出。"
