from datasets import load_dataset

ds = load_dataset("/data/courses/2025_dat450_dit247/datasets/alpaca-cleaned")
print(ds)

train = ds["train"]
for row in train.select(range(5)):
    print("INSTRUCTION:", row["instruction"])
    print("INPUT:", repr(row["input"]))
    print("OUTPUT:", row["output"][:300])
    print("-" * 40)

with_input = sum(1 for x in train["input"] if x and x.strip())
print(f"{with_input} of {len(train)} examples have an input")
