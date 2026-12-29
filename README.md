# JEPA Anatomy

**How a world model imagines, piece by piece.**

A local web app to study how world models based on Joint Embedding Predictive Architectures (JEPA), the approach proposed by Yann LeCun, behave. You move objects in a small simulated world, and the app shows what the model sees, what it expects and how it plans. All computations are real and run on your computer. The interface is in English and Italian: switch with the button at the top right.

![The Build tab: the agent reached two goals on its own, with an obstacle and a closed door](img/build.png)

There are four models. The first three were trained from pixels and their authors published the weights:

- [LeWorldModel](https://github.com/lucas-maes/le-wm) (Maes, Le Lidec, Scieur, LeCun, Balestriero, 2026; [paper](https://arxiv.org/abs/2603.19312)): one level, 18 million parameters.
- [H-JEPA](https://github.com/kevinghst/H-JEPA) (Zhang, Terver, Rabbat, LeCun, Balestriero, 2026; [paper](https://arxiv.org/abs/2610.06805)): three levels, one on top of the other, 21.7 million parameters.
- [D-JEPA](https://github.com/NEBULIS-Lab/D-JEPA) (Liu et al., 2026; [paper](https://arxiv.org/abs/2609.24749)), for decisions: two world models imagine the same 63 attempts, and a small module learned from real outcomes picks one. 36.4 million parameters.
- [LLM-JEPA](https://github.com/rbalestr-lab/llm-jepa) (Huang, LeCun, Balestriero, 2025; [paper](https://arxiv.org/abs/2509.14252)), for text generation: a way of training a language model, not a model. Its authors published no weights, so **we trained two small twins**, with and without it, starting from [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).

## Start

You need macOS, Windows or Linux and Python 3.10 or later. From the project folder:

- **macOS and Linux**: in the terminal, `bash start.command`
- **Windows**: double-click `start.bat`

The first start installs three libraries. Then the app window opens; if it does not, go to http://127.0.0.1:8430. The page offers to download the model of each world (72 to 271 MB, once). To quit, press `Ctrl+C` in the terminal.

| World | Model | What happens in it |
|---|---|---|
| Push-T | LeWorldModel | A ball pushes a T-shaped block |
| TwoRoom | LeWorldModel | A ball moves between two rooms through a door |
| FourRoom | H-JEPA | A ball crosses four rooms while another one, out of control, distracts |
| Push-T: choose the move | D-JEPA | 63 attempts are imagined, one is chosen, then all are carried out to see who was right |
| Text | LLM-JEPA | A sentence is said in other words, a text is carried on, two texts are compared |

## What you can study

| Tab | Question |
|---|---|
| Architecture | What are the pieces, and why does a JEPA not draw the future? |
| From picture to numbers | Where does the encoder look, and what is inside the 192 numbers? |
| The action | Does the model know what each action does? Which move explains what happened? |
| The prediction | How far does imagination drift from reality? |
| Latent space | Are similar scenes close together? What does SIGReg prevent, and what can escape it? |
| Surprise | Does the model notice a teleporting object? |
| What if…? | A hidden current pushes the ball: can one observed move correct the predictions of the others? |
| Energy | How far is the goal, according to the model? |
| Planning | Can it reach a goal by imagining hundreds of futures? |
| Hierarchy (FourRoom) | What do the upper levels foresee, and what do they forget? |
| Build (TwoRoom, FourRoom) | Can it move on its own in a space you drew? How familiar is that space? |
| One decision, Many scenes (D-JEPA) | Who picks the attempt that works: each world model alone, the average of their rankings, or D-JEPA? |
| Two twins (LLM-JEPA) | Same model, same data: what changes if it must also predict meaning? |
| Generating text (LLM-JEPA) | Which token comes next, how sure is the model, and what were the alternatives? |
| Comparing two texts, Ten pairs (LLM-JEPA) | Can a language model tell that two sentences mean the same, or does everything look alike to it? |

World models do need training: these learned from recordings of their own world. What they do not need is new training for each goal. In the Build tab you can see how far this goes: small changes to the space are fine, but without the walls between the rooms the model predicts worse than answering "nothing changes".

## How faithful it is

- The engine is written in NumPy and gives the same numbers as PyTorch on the published weights (`test/test_reference.py`; differences below 1e-4).
- H-JEPA plans with the horizons published by its authors, but they improve the plans with gradients; here the search draws and selects, as in LeWorldModel. Success rates are not comparable with the paper.
- D-JEPA: on the 256 test scenes released by its authors, the module in this app makes the same 256 choices they recorded: 223 successes, against 214 for LeWorldModel and 197 for TD-JEPA. The paper's 225 adds a second adaptation, not included here. The plain average of the two rankings reaches 224. The scenes in the app are ours, so their results are not comparable.
- LLM-JEPA: **the twins are not trained yet**, so the Text world is not ready. `bash train/run.sh` trains and measures them. They are small, and trained without searching for the best settings: they will not measure the method at its best.
- The worlds reproduce physics and drawing of [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) and of the H-JEPA repository, where the models were trained. For LeWorldModel the action statistics, which the weights do not include, come from two public model cards: [Push-T](https://huggingface.co/latenthorizon/lewm-pusht) and [TwoRoom](https://huggingface.co/fracapuano/lewm-tworoom-c25).
- The model never says where it imagines the objects. The app works it out by comparing its numbers with thousands of known scenes: this readout is ours, not part of the model, and has a small error of its own.

## Troubleshooting

| Problem | Solution |
|---|---|
| "Port 8430 is in use" | The app may already be open. Otherwise: `PORT=8431 bash start.command`; on Windows, in the Command Prompt: `set PORT=8431 && start.bat` |
| Planning is slow | Lower futures per round or rounds |
| The download fails | Try again; or put the file yourself in `models/<world>/weights.pt` (addresses in `engine/weights.py`) |

## Reading the code

- `engine/lewm.py`: LeWorldModel, the anti-collapse term and the planner.
- `engine/hjepa.py`: the upper levels of H-JEPA and the plan from the top down.
- `engine/djepa.py`: the 63 candidates and the module that chooses.
- `engine/text.py`: the language model, its tokenizer and the twins.
- `train/`: how the twins are trained and measured. Needs torch, transformers and peft.
- `engine/worlds.py`: physics and drawing of the worlds, and the spaces you build.
- `engine/readout.py`: how positions are read from the numbers.
- `engine/weights.py`: downloads the weights and reads them without running any code they may contain.
- `server.py` and `web/`: the local server and the page. Every text is written in both languages, side by side: `tx(Italian, English)`.

```bash
.venv/bin/python test/test_engine.py
.venv/bin/python test/test_reference.py   # needs torch and transformers
```

## License

[MIT](LICENSE). LeWorldModel, H-JEPA, TD-JEPA and stable-worldmodel are MIT licensed by their authors; SmolLM2, the D-JEPA code and LLM-JEPA, with the sentences used here, are Apache 2.0. The authors of D-JEPA have not chosen a license for its weights yet: the app downloads them from their page and does not redistribute them.
