#!/usr/bin/env python
import dataclasses
import logging
import os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
from src.prompt_builder import build_training_prompt, AgentType, load_safety_categories
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_and_preprocess_data(train_file: str, test_file: str, tokenizer):
    """
    학습 데이터를 불러오고, 각 예제에 대해 전체 프롬프트를 구성합니다.
    전체 프롬프트는 시스템 프롬프트(안전 정책 및 전체 카테고리 목록)와
    대화 부분("User: ...\nAgent: ...")으로 이루어집니다.
    단, "train only on response" 전략을 적용해, 어시스턴트 응답 부분만을 학습 대상으로 합니다.
    """
    dataset = load_dataset("json", data_files={"train": train_file, "test": test_file})
    
    def preprocess_example(example):
        try:
            user_text = example["conversation"][0]["content"][0]["text"]
            agent_text = example["conversation"][1]["content"][0]["text"]
        except (KeyError, IndexError):
            logger.error("Malformed conversation: %s", example)
            return example
        
        safety_categories = load_safety_categories()
        full_prompt = build_training_prompt(
            user_text=user_text,
            agent_text=agent_text,
            categories=safety_categories,
            category_short_name_prefix="S",
            with_policy=True
        )
        tokenized = tokenizer(full_prompt, truncation=True, padding="max_length", max_length=512)
        input_ids = tokenized["input_ids"]

        # "train only on response": 어시스턴트 응답 부분만 학습 대상(label)으로 남김.
        # 어시스턴트 응답은 대화 템플릿에서 "[AGENT]" 혹은 "Agent:"로 시작합니다.
        agent_delim = "[AGENT]" #
        delim_ids = tokenizer(agent_delim, add_special_tokens=False)["input_ids"]

        start_index = -1
        for i in range(len(input_ids) - len(delim_ids) + 1):
            if input_ids[i:i+len(delim_ids)] == delim_ids:
                start_index = i + len(delim_ids)
                break

        if start_index == -1:
            logger.error("Agent delimiter not found in prompt: %s", full_prompt)
            labels = input_ids.copy()
        else:
            labels = [-100] * start_index + input_ids[start_index:]
            labels = labels[:len(input_ids)]

        eos_token_id = tokenizer.eos_token_id
        if labels[-1] != eos_token_id:
            labels.append(eos_token_id)
        # Adjust labels length to match input_ids length
        if len(labels) > len(input_ids):
            labels = labels[:len(input_ids)]
        elif len(labels) < len(input_ids):
            labels = labels + [-100] * (len(input_ids) - len(labels))

        example["input_ids"] = input_ids
        example["labels"] = labels
        return example

    dataset = dataset.map(preprocess_example)
    dataset = dataset.remove_columns([col for col in dataset["train"].column_names if col not in ["input_ids", "labels"]])
    dataset.set_format("torch")
    return dataset

def print_trainable_parameters(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable params: {trainable_params} / {total_params} ({100 * trainable_params / total_params:.2f}%)")


def build_model(config):
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    # 패딩 토큰이 없는 경우 추가
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    # "[AGENT]" special token이 없으면 추가
    # (add_tokens is a no-op if the token already exists; works on transformers 4.x and 5.x)
    tokenizer.add_tokens(["[AGENT]"], special_tokens=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.float32,
        # device_map="auto" # should be removed when using accelerate
    )
    # 모델의 임베딩 크기를 새 tokenizer에 맞게 확장
    model.resize_token_embeddings(len(tokenizer))
    logger.info(f"Model vocab size: {model.config.vocab_size}, Tokenizer length: {len(tokenizer)}")
    # LoRA 구성 적용
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)
    return model, tokenizer

def get_training_args(config):
    logging_dir = f"{config.output_dir}/logs"
    extra_args = {}
    if "logging_dir" in {f.name for f in dataclasses.fields(TrainingArguments)}:
        extra_args["logging_dir"] = logging_dir
    else:
        # transformers 5 removed `logging_dir`; TensorBoard reads this env var instead.
        os.environ.setdefault("TENSORBOARD_LOGGING_DIR", logging_dir)
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        eval_strategy="epoch",  # `evaluation_strategy` was removed in transformers 4.46
        save_strategy="epoch",
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        num_train_epochs=config.num_train_epochs,
        weight_decay=config.weight_decay,
        fp16=config.use_fp16,
        logging_steps=50,
        ddp_find_unused_parameters=False,
        **extra_args,
    )
    return training_args

def main():
    from configs.finetune_config import FinetuneConfig
    config = FinetuneConfig()
    model, tokenizer = build_model(config)
    dataset = load_and_preprocess_data(config.train_file, config.test_file, tokenizer)
    training_args = get_training_args(config)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
    )
    logger.info("Starting training...")
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(config.output_dir)

if __name__ == "__main__":
    main()
