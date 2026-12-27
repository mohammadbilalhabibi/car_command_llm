# Model card: car-350m

A LoRA adapter for [Granite 4.0 350M](https://huggingface.co/ibm-granite/granite-4.0-350m) that turns one German or English
sentence to a car into one line of JSON: a function call, a question, or "decline".

| | |
| --- | --- |
| Base model | IBM Granite 4.0 350M, revision bd8a1497, Apache 2.0 |
| Files in `model/adapter` | `adapter_model.safetensors` (16 bit, 13 MB), `adapter_config.json`, `training.json` (which run and which training data) |
| Changed layers | attention and feed-forward layers of all 28 blocks, rank 16, alpha 32, 6.65 million numbers |
| Training | 24,475 German and English sentences, 2 epochs (3,060 steps with 16 sentences), 16-bit numbers, about two hours of computing on a laptop graphics card with 2 GB (GeForce MX350) |
| Input | the sentence like the output of a speech recognition: lower case, no punctuation, no list of functions |
| Output | for example `{"act":"set_window","change":"open","zone":"driver"}`, `{"ask":"navigate"}`, `{"decline":true}` |

## Results of the published version

<!-- CARD:START -->
| Test (4 bit file, with threshold and validator) | Sentences | False actions | Wrong actions | Coverage |
| --- | ---: | ---: | ---: | ---: |
| T2b German | 824 | 10.0 % | 0.8 % | 83.4 % |
| T2b the same in Bavarian | 824 | 16.6 % | 2.1 % | 23.3 % |
| T2 natural Bavarian | 315 | 10.2 % | 0.6 % | 25.8 % |
| T3 home to car | 480 | 0.0 % | 7.9 % | 84.7 % |
| T5 traps | 240 | 4.2 % | – | – |
| T1 like the training | 2,029 | 1.0 % | 1.7 % | 83.2 % |
| T1 German | 1,017 | 1.0 % | 2.6 % | 81.1 % |
| T1 English | 1,012 | 1.0 % | 0.8 % | 85.3 % |
| T1b needed part missing | 326 | 4.9 % | 0.0 % | 84.0 % |
| T3b room at home | 176 | 4.0 % | – | – |
| T4 driver commands | 643 | 6.2 % | 0.7 % | 70.6 % |
<!-- CARD:END -->

What the numbers mean, how they were measured and what they are compared with is in the [README](README.md).

**Do the smaller files answer like the original?** The answers to 50 development sentences, compared with the model in PyTorch
(32-bit numbers, without a fixed answer format):

<!-- PARITY:START -->
| File | sentences | same answer | largest difference of a probability (only the same answers) |
| --- | ---: | ---: | ---: |
| f16 | 50 | 50 | 0.0024 |
| Q8_0 | 50 | 50 | 0.0712 |
| Q4_K_M | 50 | 47 | 0.4655 |
<!-- PARITY:END -->

## Use

```bash
pip install -r requirements-train.txt
python -m car_llm.download model llama
python -m car_llm.export --adapter model/adapter --name car-350m     # merges the adapter, writes the files for llama.cpp
python -m car_llm.demo
```

## Limits

- It is a study project for a simulated car. **Do not connect it to a real car.**
- It knows only the 24 functions from its training. A new function needs new training sentences.
- It understands German and English. Bavarian was only tested, not trained, and most Bavarian commands are not carried out.
- It needs the threshold: if the model is less than 90.7 % sure of its choice, the car has to ask. Without this, it has 28.0 %
  instead of 10.0 % false actions in German T2b.
- It can be very sure and wrong. Known examples from the tests: "rear fans off" switches off the rear window heating, and adding
  an artist or a title to a playlist often plays music, although this car cannot change playlists.
- The 4-bit file *opens* the window for "mach das fenster auf der fahrerseite zu" (close it). The 8-bit and 16-bit files close
  it.
- It never saw the output of a real speech recognition, so mishearings, noise and broken-off speech are not tested.
- It sees one sentence at a time and knows neither the last sentence nor the state of the car.
- The answer needs the validator behind it. The model alone can invent a name or a number.

## Data and licences

The training sentences come from MASSIVE 1.1 (CC BY 4.0) and from a grammar in this repository. No sentence from the share-alike
sources (NaLiBaSID and xSID, CC BY-SA 4.0) was used for the training; they are only in the tests T2 and T2b; the sources of the
tests are in [data/LICENCES.md](data/LICENCES.md). The base model is under Apache 2.0. The code, this adapter and T5 are under
the [MIT licence](LICENSE).
