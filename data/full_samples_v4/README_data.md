# GreenVLM v4 dataset

Deterministic (seed 42); dedup by md5 of decoded RGB pixels; 250 samples/task;
one question per unique image within a task; images saved at original resolution.

| task | n | source | split | selection rule |
|---|---|---|---|---|
| DocVQA | 250 | lmms-lab/DocVQA (DocVQA) | validation | first 250 unique images |
| ChartQA | 250 | HuggingFaceM4/ChartQA | test | 125 human + 125 augmented, unique images, interleaved |
| POPE_random | 250 | lmms-lab/POPE | test | category=random, 125 yes/125 no, unique images |
| POPE_popular | 250 | lmms-lab/POPE | test | category=popular, 125 yes/125 no, unique images |
| POPE_adversarial | 250 | lmms-lab/POPE | test | category=adversarial, 125 yes/125 no, unique images |
| COCO | 250 | lmms-lab/COCO-Caption | val | first 250 unique images, all reference captions |
