import torch
from datasets import Dataset
from swanlab.integration.transformers import SwanLabCallback
from qwen_vl_utils import process_vision_info
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    AutoTokenizer
)
import swanlab
import json


def process_func(example):
    """
    将数据集进行预处理
    """
    MAX_LENGTH = 8192  # 最大序列长度，超过则截断
    input_ids, attention_mask, labels = [], [], []  # 初始化空列表，用于存放拼接后的 input_ids、attention_mask 和 labels
    conversation = example["conversations"]  # 从样本中取出对话字段
    input_content = conversation[0]["value"]  # 第一句为用户输入，取其 value 字段
    output_content = conversation[1]["value"]  # 第二句为模型应输出的内容，取其 value 字段
    file_path = input_content.split("<|vision_start|>")[1].split("<|vision_end|>")[0]  # 从 input_content 中解析出图片路径（在标记对之间）
    messages = [  # 构造一个 messages 列表，符合处理器期望的输入格式（包含图片和文本的组合）
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": f"{file_path}",  # 将解析出的图片路径放入 image 字段
                    "resized_height": 280,  # 指定缩放后的高度（预处理时可能使用）
                    "resized_width": 280,  # 指定缩放后的宽度
                },
                {"type": "text", "text": "COCO Yes:"},  # 加入一个文本提示，作为上文的一部分
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )  # 使用 processor 将 messages 转为模型所需的文本模板（未进行 tokenize，且添加生成提示）

    """
    TODO
    这里需要注意检查 process_vision_info 是否有用时序建模！！！！！！！！
    如果只能处理图片信息，需要重写，或者改用ViT
    """
    image_inputs, video_inputs = process_vision_info(messages)  # 使用自定义工具对视觉信息进行预处理，返回图像和视频的输入数据
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )  # 通过 processor 对文本和视觉输入进行编码并返回 PyTorch tensors



    inputs = {key: value.tolist() for key, value in inputs.items()}  # 将 tensors 转成 list，便于后续与 response 进行拼接（list 拼接更直接）
    instruction = inputs  # 将处理好的 inputs 作为 instruction 基础部分

    response = tokenizer(f"{output_content}", add_special_tokens=False)  # 将输出内容（目标文本）用 tokenizer 编码为 id 列表，便于拼接到输入后面

    input_ids = (
            instruction["input_ids"][0] + response["input_ids"] + [tokenizer.pad_token_id]
    )  # 拼接输入的 input_ids（第一条）和目标的 input_ids，最后加一个 pad_token_id 作为结尾标记

    attention_mask = instruction["attention_mask"][0] + response["attention_mask"] + [1]  # 拼接 attention_mask：输入部分 + 输出部分，末尾补 1 表示该位置是有效令牌
    labels = (
            [-100] * len(instruction["input_ids"][0])
            + response["input_ids"]
            + [tokenizer.pad_token_id]
    )  # 构造 labels：输入部分对应的 label 用 -100 屏蔽（不参与损失），输出部分为实际 token id，末尾为 pad_token_id
    if len(input_ids) > MAX_LENGTH:  # 如果长度超过最大长度，则进行截断，避免超过模型最大序列限制
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    input_ids = torch.tensor(input_ids)  # 将 input_ids 转换为 torch.tensor
    attention_mask = torch.tensor(attention_mask)  # 将 attention_mask 转换为 torch.tensor
    labels = torch.tensor(labels)  # 将 labels 转换为 torch.tensor
    inputs['pixel_values'] = torch.tensor(inputs['pixel_values'])  # 将预处理得到的 pixel_values（图像像素张量）转为 tensor
    inputs['image_grid_thw'] = torch.tensor(inputs['image_grid_thw']).squeeze(0)  # 将 image_grid_thw 转为 tensor 并去掉最外层的 batch 维度（1,h,w -> h,w）
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels,
            "pixel_values": inputs['pixel_values'], "image_grid_thw": inputs['image_grid_thw']}


def predict(messages, model):
    # 准备推理
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    # 生成输出
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    return output_text[0]


# # 在modelscope上下载Qwen2-VL模型到本地目录下
# model_dir = snapshot_download("Qwen/Qwen2-VL-2B-Instruct", cache_dir="./", revision="master")
#
# # 使用Transformers加载模型权重
tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/CI_fineTuning/Qwen2.5-VL-7B-Instruct", use_fast=False, trust_remote_code=True)

# 记载本地qwen-2.5-VL
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "/root/autodl-tmp/CI_fineTuning/Qwen2.5-VL-7B-Instruct",
    torch_dtype="auto",
    device_map="auto"
)
# default processer
processor = AutoProcessor.from_pretrained("/root/autodl-tmp/CI_fineTuning/Qwen2.5-VL-7B-Instruct")

model.enable_input_require_grads()  # 开启梯度检查点时，要执行该方法

# 处理数据集：读取json文件
# 拆分成训练集和测试集，保存为data_vl_train.json和data_vl_test.json
train_json_path = "data_vl.json"  # 指定原始数据 JSON 文件路径
with open(train_json_path, 'r') as f:  # 打开 JSON 文件以读取原始数据
    data = json.load(f)  # 解析 JSON 内容为 Python 对象（通常为列表）
    train_data = data[:-4]  # 将除最后 4 条之外的数据作为训练数据（切片操作）
    test_data = data[-4:]  # 将最后 4 条作为测试/验证数据（切片操作）

with open("data_vl_train.json", "w") as f:  # 将训练数据写入到新的 JSON 文件
    json.dump(train_data, f)  # 将 train_data 序列化为 JSON 并写入文件

with open("data_vl_test.json", "w") as f:  # 将测试数据写入到另一个 JSON 文件
    json.dump(test_data, f)  # 将 test_data 序列化为 JSON 并写入文件

train_ds = Dataset.from_json("data_vl_train.json")  # 从刚保存的训练 JSON 文件创建 HuggingFace Dataset
train_dataset = train_ds.map(process_func)  # 使用 process_func 对数据集逐条预处理并返回新数据集

# 配置LoRA
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,  # 任务类型：因果语言建模（用于生成式模型的微调）
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # 要应用 LoRA 的模块列表
    inference_mode=False,  # 设置为 False 表示用于训练（非推理/评估模式）
    r=64,  # LoRA 的秩（低秩近似的维度）
    lora_alpha=16,  # LoRA 放缩系数（用于调整权重更新幅度）
    lora_dropout=0.05,  # 在应用 LoRA 的层上使用的 dropout 比例
    bias="none",  # 是否在 LoRA 中保留偏置项，这里选择不保留
)

# 获取LoRA模型
peft_model = get_peft_model(model, config)  # 根据基础模型和 LoRA 配置包装出可训练的 PEFT 模型

# 配置训练参数
args = TrainingArguments(
    output_dir="./output/Qwen2-VL-2B",  # 模型检查点和输出保存目录
    per_device_train_batch_size=4,  # 每个设备上的训练批次大小
    gradient_accumulation_steps=4,  # 梯度累积步数，用于模拟更大 batch
    logging_steps=10,  # 日志记录间隔（步数）
    logging_first_step=5,  # 首次记录日志的步数
    num_train_epochs=2,  # 训练轮数
    save_steps=100,  # 模型保存间隔（步数）
    learning_rate=1e-4,  # 学习率
    save_on_each_node=True,  # 如果分布式训练，则在每个节点都保存检查点
    gradient_checkpointing=True,  # 启用梯度检查点以节省显存
    report_to="none",  # 禁用外部日志上报（如 wandb、tensorboard），只使用本地日志
)

# 设置SwanLab回调
swanlab_callback = SwanLabCallback(
    project="Qwen2.5-VL-7B-finetune",  # SwanLab 项目名
    experiment_name="qwen2-vl-coco2014",  # 实验名称
    config={
        "model": "https://modelscope.cn/models/Qwen/Qwen2-VL-2B-Instruct",  # 原始模型引用（仅作记录）
        "dataset": "https://modelscope.cn/datasets/modelscope/coco_2014_caption/quickstart",  # 数据集来源记录
        "github": "https://github.com/datawhalechina/self-llm",  # 项目源码引用
        "prompt": "COCO Yes: ",  # 使用的提示模板（记录用）
        "train_data_number": len(train_data),  # 记录训练数据量
        "lora_rank": 64,  # 记录 LoRA 配置的秩
        "lora_alpha": 16,  # 记录 LoRA 的 alpha
        "lora_dropout": 0.1,  # 记录 LoRA 的 dropout（注意此处和上面 config 中略有不同，可能是记录值）
    },
)
"""
TODO
怀疑是在这个地方加入强化学习代码
还需要找一下千问官方代码，有没有强化学习对应代码
"""
# 配置Trainer
trainer = Trainer(
    model=peft_model,  # 要训练的模型（已包装为 PEFT 模型）
    args=args,  # 训练参数
    train_dataset=train_dataset,  # 训练数据集
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),  # 数据整理器，负责批量填充和键对齐
    callbacks=[swanlab_callback],  # 训练回调列表（用于记录和监控）
)

# 开启模型训练
trainer.train()  # 启动训练过程，开始按配置的 epochs/steps 训练模型

# ====================测试模式===================
# 配置测试参数
val_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,  # 验证时的任务类型，也为因果语言建模
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # 与训练时相同的目标模块
    inference_mode=True,  # 设置为 True 表示用于推理/评估模式（不会训练这些参数）
    r=64,  # LoRA 秩（用于加载时保持一致）
    lora_alpha=16,  # LoRA alpha（用于加载时保持一致）
    lora_dropout=0.05,  # LoRA dropout（用于加载时保持一致）
    bias="none",  # 偏置设置
)

# 获取测试模型
val_peft_model = PeftModel.from_pretrained(model, model_id="./output/Qwen2-VL-2B/checkpoint-62", config=val_config)  # 从保存的 checkpoint 加载 LoRA 参数用于推理

# 读取测试数据
with open("data_vl_test.json", "r") as f:  # 打开之前保存的测试 JSON 文件
    test_dataset = json.load(f)  # 解析为 Python 对象（列表）

test_image_list = []  # 初始化一个列表用于存放 SwanLab 的 Image 对象（含预测结果和路径）
for item in test_dataset:  # 遍历测试集中的每一条样本
    input_image_prompt = item["conversations"][0]["value"]  # 取出包含图片路径的输入字段
    # 去掉前后的<|vision_start|>和<|vision_end|>
    origin_image_path = input_image_prompt.split("<|vision_start|>")[1].split("<|vision_end|>")[0]  # 解析出原始图片路径

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": origin_image_path
            },
            {
                "type": "text",
                "text": "COCO Yes:"
            }
        ]}]

    response = predict(messages, val_peft_model)  # 使用 predict 函数对单条消息进行推理，得到模型回复文本
    messages.append({"role": "assistant", "content": f"{response}"})  # 将模型回复 append 到 messages 中（用于记录打印）
    print(messages[-1])  # 打印本次预测的 assistant 条目

    test_image_list.append(swanlab.Image(origin_image_path, caption=response))  # 将预测结果作为 SwanLab Image 对象加入列表

swanlab.log({"Prediction": test_image_list})  # 将预测列表记录到 SwanLab（用于可视化、结果保存等）

# 在Jupyter Notebook中运行时要停止SwanLab记录，需要调用swanlab.finish()
swanlab.finish()  # 结束 SwanLab 的记录会话
