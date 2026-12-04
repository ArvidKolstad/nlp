import torch


def build_prompt(example, prompt_no_input, prompt_with_input):
    """Return {"prompt": formatted_template, "answer": example["output"]}.

    Choose the template according to whether input contains non-whitespace text.
    Keep the answer separate; an empty output at inference still needs a prompt.
    """
    instruction = example["instruction"]
    inp = example.get("input", "") or ""
    output = example["output"]

    # TODO[student]: Choose and format the template; return prompt and answer.

    if len(inp.strip()) == 0:
        formated_template = prompt_no_input.format(instruction=instruction)

    else:
        formated_template = prompt_with_input.format(instruction=instruction, input=inp)

    return {"prompt": formated_template, "answer": output}


def tokenize_helper(batch, tokenizer, max_length):
    """Tokenize ONE prompt/answer example into unpadded SFT lists.

    Return equally sized input_ids, attention_mask, and labels lists. Supervise
    response tokens only. For an unusable example, return three empty lists.
    Follow the EOS/truncation and boundary convention in assignment.md, Step 1.2.
    """
    # TODO[student]: Tokenize, append EOS, truncate, and create response-only labels.
    tokenized_prompt = tokenizer(batch["prompt"], add_special_tokens=False).data[
        "input_ids"
    ]
    tokenized_answer = tokenizer(" " + batch["answer"], add_special_tokens=False).data[
        "input_ids"
    ]
    if (len(tokenized_prompt) + 1 > max_length) or (len(tokenized_prompt) == 0):
        input_ids = []
        labels = []
        attention_mask = []
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
    if tokenized_answer[-1] == tokenizer.eos_token_id:
        tokenized_answer.pop(-1)

    input_ids = (tokenized_prompt + tokenized_answer + [tokenizer.eos_token_id])[
        :max_length
    ]
    labels = (
        [-100 for _ in tokenized_prompt] + tokenized_answer + [tokenizer.eos_token_id]
    )[:max_length]

    attention_mask = [1 for _ in input_ids]

    assert len(input_ids) == len(labels) == len(attention_mask)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def create_data_collator(tokenizer):
    """Return a collator that dynamically right-pads a nonempty batch.

    Padding values: input_ids=PAD, attention_mask=0, labels=-100. Return three
    torch.long tensors of shape (batch_size, longest_length). See Step 1.3.
    """

    def data_collator(batch):
        # Provided: convert the examples' lists into integer tensors.
        input_ids_list = []
        attention_masks_list = []
        labels_list = []
        max_len = 0
        for example in batch:
            input_ids = torch.tensor(example["input_ids"], dtype=torch.long)
            attention_mask = torch.tensor(example["attention_mask"], dtype=torch.long)
            labels = torch.tensor(example["labels"], dtype=torch.long)
            input_ids_list.append(input_ids)
            attention_masks_list.append(attention_mask)
            labels_list.append(labels)
            max_len = max(max_len, len(input_ids))

        # TODO[student]: Find this batch's longest input sequence; assign max_len.

        def pad_to_max(x_list, pad_value):
            """Right-pad the 1D tensors to max_len and stack them."""
            # TODO[student]: Preserve real values; append padding and return a stack.
            padded_x = []
            for x in x_list:
                pad_length: int = max_len - x.shape[0]
                pad = torch.cat((x, torch.full([pad_length], pad_value)))
                padded_x.append(pad)
            return torch.stack(padded_x)

        # Provided: use a different padding value for each field.
        pad_id = tokenizer.pad_token_id
        batch_input_ids = pad_to_max(input_ids_list, pad_value=pad_id)
        batch_attention_mask = pad_to_max(attention_masks_list, pad_value=0)
        batch_labels = pad_to_max(labels_list, pad_value=-100)

        return {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
            "labels": batch_labels,
        }

    return data_collator
