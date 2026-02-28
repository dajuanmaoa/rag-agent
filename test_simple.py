from datasets import load_dataset

# 加载 SQuAD v2.0 数据集
squad_v2 = load_dataset("squad_v2")

# 分离训练集和验证集 (我们主要用验证集来测试 Agent)
train_data = squad_v2["train"]
validation_data = squad_v2["validation"]

print(f"训练集大小: {len(train_data)}")
print(f"验证集大小: {len(validation_data)}")
print("\n验证集示例 (可回答问题):")
# 查找一个可回答问题示例
answerable_example = next(item for item in validation_data if item['answers']['text'])
print(answerable_example)

print("\n验证集示例 (不可回答问题):")
# 查找一个不可回答问题示例
unanswerable_example = next(item for item in validation_data if not item['answers']['text'])
print(unanswerable_example)







