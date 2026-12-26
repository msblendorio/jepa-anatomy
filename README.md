# JEPA Anatomy

**How a world model imagines, piece by piece.**

A local web app to study how world models based on Joint Embedding Predictive Architectures (JEPA), the approach proposed by Yann LeCun, behave. You move objects in a small simulated world, and the app shows what the model sees, what it expects and how it plans. All computations are real and run on your computer. The interface is in English and Italian: switch with the button at the top right.

![The prediction tab: the real scene and, in purple, where the model imagines the objects](img/prediction.png)

The model is [LeWorldModel](https://github.com/lucas-maes/le-wm) (Maes, Le Lidec, Scieur, LeCun, Balestriero, 2026; [paper](https://arxiv.org/abs/2603.19312)): 18 million parameters, trained from pixels, with the weights published by the authors.

## Start

You need macOS, Windows or Linux and Python 3.10 or later. From the project folder:

- **macOS and Linux**: in the terminal, `bash start.command`
- **Windows**: double-click `start.bat`

The first start installs three libraries. Then the app window opens; if it does not, go to http://127.0.0.1:8430. The page offers to download the model of each world (72 MB, once). To quit, press `Ctrl+C` in the terminal.

| World | What happens in it |
|---|---|
| Push-T | A ball pushes a T-shaped block |
| TwoRoom | A ball moves between two rooms through a door |

## What you can study

| Tab | Question |
|---|---|
| Architecture | What are the pieces, and why does a JEPA not draw the future? |
| From picture to numbers | Where does the encoder look, and what is inside the 192 numbers? |
| The action | Does the model know what each action does? |
| The prediction | How far does imagination drift from reality? |
| Latent space | Are similar scenes close together? What does SIGReg prevent? |
| Surprise | Does the model notice a teleporting object? |
| Energy | How far is the goal, according to the model? |
| Planning | Can it reach a goal by imagining hundreds of futures? |

## How faithful it is

- The engine is written in NumPy and gives the same numbers as PyTorch on the published weights (`test/test_reference.py`; differences around 1e-5).
- The two worlds reproduce physics and drawing of [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), where the model was trained. The action statistics, which the weights do not include, come from two public model cards: [Push-T](https://huggingface.co/latenthorizon/lewm-pusht) and [TwoRoom](https://huggingface.co/fracapuano/lewm-tworoom-c25).
- The model never says where it imagines the objects. The app works it out by comparing its numbers with thousands of known scenes: this readout is ours, not part of the model, and has a small error of its own.

## Troubleshooting

| Problem | Solution |
|---|---|
| "Port 8430 is in use" | The app may already be open. Otherwise: `PORT=8431 bash start.command`; on Windows, in the Command Prompt: `set PORT=8431 && start.bat` |
| Planning is slow | Lower futures per round or rounds |
| The download fails | Try again; or put the file yourself in `models/pusht/weights.pt` or `models/tworooms/weights.pt` |

## Reading the code

- `engine/lewm.py`: the whole model, the anti-collapse term and the planner.
- `engine/worlds.py`: physics and drawing of the two worlds.
- `engine/readout.py`: how positions are read from the numbers.
- `engine/weights.py`: downloads the weights and reads them without running any code they may contain.
- `server.py` and `web/`: the local server and the page. Every text is written in both languages, side by side: `tx(Italian, English)`.

```bash
.venv/bin/python test/test_engine.py
.venv/bin/python test/test_reference.py   # needs torch and transformers
```

## License

[MIT](LICENSE). LeWorldModel and stable-worldmodel are MIT licensed by their authors.
