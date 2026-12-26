# B-WISENet

B-WISENet is a PyTorch model for channel estimation in massive MIMO-OFDM systems. It uses 34,935 trainable parameters to refine 32 selected beams across base-station arrays with 64, 128, or 256 antennas. (We will update detailly after accepted)

## Dataset

Download the dataset from [OneDrive](https://1drv.ms/f/c/b561ea4a1eebc06b/IgBH-_a6CvdqSIXWhePNMSdOAYjVE-P_kAAy9yyWZNrLQEU?e=zBP3Om).

If the link is unavailable or you have questions about the dataset, please contact [Phuoc Long Huynh](https://scholar.google.com/citations?user=_BoVMQsAAAAJ&hl=vi) at [hphuoclong24@gmail.com](mailto:hphuoclong24@gmail.com).

Place the extracted files under `data/CDL/` or `data/TDL/`. Each channel directory should contain `train`, `val`, `test_nr1`, `test_nr2`, and `test_nr4`. Each split contains a `cir_manifest.json` file and numbered `cir_XXXXX.npz` files.

## Installation

Use Python 3.10 or later. Install the dependencies from the directory containing [main.py](main.py).

```bash
python -m pip install "torch>=2.5" numpy tqdm
```

## Training

Run the command for the channel model you want to train.

```bash
python main.py train --data-root data --channel CDL
python main.py train --data-root data --channel TDL
```

By default, training runs for 60 epochs with a batch size of 128. The script selects the checkpoint with the lowest validation NMSE and evaluates it on all three test splits. Add `--no-test` to skip testing or `--resume` to continue an interrupted training run.

## Evaluation

To evaluate a saved checkpoint, run the corresponding command.

```bash
python main.py eval --data-root data --channel CDL --checkpoint runs/CDL/best.pt
python main.py eval --data-root data --channel TDL --checkpoint runs/TDL/best.pt
```

Use `--nr 4` to evaluate only the four-port test split. Evaluation reports retained-beam and full-channel NMSE over eight SNR levels from −10 to 25 dB. The script saves detailed results in `test_nmse.csv` and per-SNR averages in `nmse_by_SNR.csv` under `runs/CDL/` or `runs/TDL/`.
