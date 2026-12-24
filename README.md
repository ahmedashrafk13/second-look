# Second Look

[![ci](https://github.com/ahmedashrafk13/second-look/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedashrafk13/second-look/actions/workflows/ci.yml)

Reading fields off a receipt is a small job, and paying a large model for every one is wasteful. A
small model does most of it for free and makes mistakes it does not mention.

Here a 0.5B model, fine-tuned on a 4 GB laptop GPU, reads every receipt and estimates whether it got
it right. When it doubts itself, it hands the receipt to a larger model. The pair beats either model
alone and costs less than half as much as the large one.

## Results

300 receipts held out from [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2). A
receipt counts as exact only if every item, price and total is right.

| | Exact receipts | Field F1 | API cost per 1,000 |
|---|---:|---:|---:|
| Qwen2.5-0.5B, as downloaded | 0% | 0.397* | none |
| Qwen2.5-0.5B, fine-tuned here | 59.3% | 0.847 | none |
| gpt-4.1-mini, no examples | 20.7% | 0.814 | $0.30 |
| gpt-4.1-mini, 8 examples | 55.0% | 0.859 | $0.81 |
| **Fine-tuned, 40% handed over** | **65.3%** | **0.900** | **$0.35** |

\* With format errors forgiven. As written, none of its replies fits the requested structure, because
it was shown no example of it. The other scores are for replies as written, and forgiving their format
moves F1 by at most 0.011.

The combination gets 10.3 more receipts in 100 right than the large model (95% interval 5.7 to 15.0)
and 6.0 more than the small one (2.0 to 10.0). The two single models cannot be told apart on exact
receipts (+4.3, −1.7 to 10.3).

![Exact receipts against the share handed to the large model](docs/cascade.png)

### Where the small model is weak

CORD has several receipts from many shops, so some test receipts resemble training ones. Sorting the
test set by that resemblance changes the story:

| Test receipts | Small model | Large model | Together | Handed over |
|---|---:|---:|---:|---:|
| Least like the training set | 30.3% | **46.5%** | 43.4% | 68% |
| Middle third | 69.3% | 60.4% | **72.3%** | 33% |
| Most like it | 78.0% | 58.0% | **80.0%** | 21% |

On layouts it has not seen, the fine-tuned model loses to a general one, and the average hides
that. The hand-over rule was never told which receipts are unfamiliar, yet it passes on
three times as many of them. For a stream of entirely new shops, the large model alone would be the
better choice.

## How it decides

The small model's reply comes with two kinds of evidence:

- **How sure it was of each token.** The lowest and the average log-probability.
- **Whether the receipt adds up.** Quantity times unit price against the line, items against the subtotal, subtotal plus tax and service against
  the total, cash minus total against the change.

A logistic regression, fitted on 100 separate receipts, turns these into a probability of being
right. The receipt is handed over when that is below the large model's own success rate on the same
100. The test receipts played no part in either choice.

| Signal | AUROC, telling right replies from wrong |
|---|---:|
| Arithmetic only | 0.80 |
| Token probability only | 0.88 |
| Both | 0.92 |

The estimate is good at the top and too hopeful at the bottom. Replies given 92% were right 92% of
the time. Those given 32% were right 15% of the time.

## Reproduce

Everything after the model calls runs on a laptop CPU, from the stored replies:

```bash
pip install -e ".[data]"
python -m secondlook.data                                             # fetch CORD v2, pinned
python -m secondlook.baselines                                        # each model alone
python -m secondlook.cascade --local results/local-lora-600.jsonl     # the combination
```

CI does exactly this on each push and fails if any number changes. To train and run the model again:

```bash
pip install -e ".[train,data]"
python -m secondlook.train --examples 600 --epochs 4 --out runs/lora-600    # 48 min, GTX 1650
python -m secondlook.local_model --adapter runs/lora-600                    # 22 min for 400
OPENAI_API_KEY=... python -m secondlook.api_model --shots 8
```

## Details that mattered

- **The dataset gives away the answer.** Every word in CORD carries a label and a row number. The
  input is rebuilt from the word positions alone, as raw OCR output would arrive.
- **Amounts stay text.** Is `1.500` one and a half or fifteen hundred? The model copies what is
  printed, and the arithmetic check reads the numbers later.
- **A price on the wrong line is wrong.** Scoring ties each price to its item, so a reply cannot
  score by listing the right numbers in the wrong places.
- **LoRA, rank 16, in full precision with gradient checkpointing.** Peak memory was 2.7 GB.
  Calibration loss was nearly flat after the second of four epochs.

## Limits

- One dataset of Indonesian receipts, one training run, one seed.
- Input is the dataset's clean text. Errors from a real OCR engine are not measured.
- The large model gets eight examples and no fine-tuning. A better prompt or a stronger model would
  move the balance.
- "No API cost" leaves out the hardware. The laptop reads one receipt in about three seconds, in
  batches of six.
- With 100 calibration receipts, the hand-over threshold is itself uncertain.

Code is MIT. CORD v2 is by Park et al. (2019), CC BY 4.0.
